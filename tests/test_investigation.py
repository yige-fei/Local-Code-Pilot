"""Offline tests for bounded multi-file investigation; no Ollama, scripted model."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import chat_service as chat
from tools import investigation as inv
from tools import python_calls as pc
from tools import repository_search as repo
from tools import structured_agent as agent

MAIN = ("from app.service import handle_request\n\n\n"
        "def start_server(data):\n"
        "    payload = load_payload(data)\n"
        "    return handle_request(payload)\n")
SERVICE = ("from app.store import save_record\n\n\n"
           "def handle_request(payload):\n"
           "    record = dict(payload)\n"
           "    return save_record(record)\n")
STORE = "def save_record(record):\n    return {'saved': record}\n"


class ScriptedModel:
    """Returns scripted replies in order and records every payload."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.payloads = []

    def __call__(self, payload):
        self.payloads.append(payload)
        return {"message": {"content": self.replies.pop(0)}}


def choose(name):
    return json.dumps({"action": "search_repository_code", "query": name})


route = choose
FINISH = json.dumps({"action": "finish", "query": ""})


class Fixture(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="localcodepilot_investigate_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for relative, text in (("app/main.py", MAIN), ("app/service.py", SERVICE),
                               ("app/store.py", STORE), (".env", "API_KEY=DO_NOT_EXPOSE\n")):
            self.write(relative, text)
        patched = patch.dict(repo.REPOSITORIES, {"localcodepilot": self.root}, clear=True)
        patched.start()
        self.addCleanup(patched.stop)
        counted = patch.object(agent.existing_agent, "execute_approved_tool",
                               wraps=agent.existing_agent.execute_approved_tool)
        self.dispatch = counted.start()
        self.addCleanup(counted.stop)

    def write(self, relative, text):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def searches(self):
        return [c.args[1]["query"] for c in self.dispatch.call_args_list
                if c.args[0] == "search_repository_code"]

    @staticmethod
    def links(result):
        return [(l["name"], l["referenced_at"], l["defined_at"], l["status"]) for l in result.links]

    def analyse(self, path, name):
        analyser = inv._Analyser()
        module = analyser.load(path)
        return inv._analyse(analyser, path, name, module.defs[name][0])


class PythonFirstInvestigationTests(Fixture):
    def test_two_file_relationship_is_established_by_python(self):
        model = ScriptedModel("start_server (app/main.py:4) calls handle_request at app/main.py:6; "
                              "it is defined at app/service.py:4 (imported at app/main.py:1).")
        result = inv.investigate("How does start_server use handle_request?", model)
        self.assertEqual(result.status, inv.LOCATED)
        self.assertEqual(self.searches(), ["start_server"])  # no search needed to follow the call
        self.assertEqual(self.links(result), [("handle_request", "app/main.py:6",
                                               ["app/service.py:4"], "STATIC_CALL_RESOLVED")])
        self.assertEqual(result.links[0]["via"], ["app/main.py:1"])
        self.assertEqual(len(model.payloads), 1)  # no routing or choice call: only the answer
        self.assertEqual(result.files, ["app/main.py", "app/service.py"])
        # main.py lines are search matches or call sites; service.py:4 is shown as context.
        self.assertEqual({c["status"] for c in result.citations}, {agent.LOCATED, agent.CONTEXT_LOCATED})
        evidence = model.payloads[0]["messages"][1]["content"]
        self.assertIn("STATIC CALLS FOLLOWED BY PYTHON", evidence)
        self.assertIn("not proof of runtime behaviour", evidence)

    def test_three_file_call_chain(self):
        model = ScriptedModel("app/main.py:6 calls handle_request (app/service.py:4), which calls "
                              "save_record at app/service.py:6, defined at app/store.py:1.")
        result = inv.investigate("How does start_server reach save_record?", model)
        self.assertEqual(result.status, inv.LOCATED)
        self.assertEqual([l[:3] for l in self.links(result)], [
            ("handle_request", "app/main.py:6", ["app/service.py:4"]),
            ("save_record", "app/service.py:6", ["app/store.py:1"])])
        self.assertEqual(result.files, ["app/main.py", "app/service.py", "app/store.py"])
        self.assertEqual([s["origin"].split("; ")[-1] for s in result.steps[1:]],
                         ["the only resolvable repository call", "save_record is named in the question"])
        self.assertEqual(len(model.payloads), 1)

    def test_duplicate_names_are_reported_as_ambiguous_not_guessed(self):
        self.write("app/legacy.py", "def handle_request(payload):\n    return None\n")
        model = ScriptedModel()
        result = inv.investigate("How does handle_request work?", model)
        self.assertEqual(result.status, inv.AMBIGUOUS_ENTRY)
        self.assertIn("app/legacy.py:1, app/service.py:4", result.detail)
        self.assertEqual((result.answer, model.payloads), ("", []))  # nothing guessed or generated

    def test_explicitly_named_module_selects_the_right_definition(self):
        self.write("app/legacy.py", "def handle_request(payload):\n    return None\n")
        self.write("tests/test_service.py", "def handle_request(payload):\n    pass\n")
        for question in ("How does handle_request in service.py save data?",
                         "How does service.handle_request save data?",
                         "How does app/service.py handle_request save data?"):
            with self.subTest(question=question):
                result = inv.investigate(question, ScriptedModel("See app/service.py:6."))
                entry = result.steps[0]["matches"][0]
                self.assertEqual((entry["path"], entry["line"]), ("app/service.py", 4))
                self.assertEqual(result.links[0]["defined_at"], ["app/store.py:1"])
        # A test-file duplicate does not make an implementation definition ambiguous.
        (self.root / "app/legacy.py").unlink()
        result = inv.investigate("How does handle_request work?", ScriptedModel("app/service.py:4"))
        self.assertEqual(result.steps[0]["matches"][0]["path"], "app/service.py")

    def test_real_calls_are_separated_from_unrelated_identifiers(self):
        self.write("app/worker.py", (
            "import json\nfrom app.store import save_record\n\n\n"
            "def run_job(items, key):\n"
            "    def helper(x):\n        return x\n"
            "    value = items.get(key)\n"
            "    text = json.dumps(value)\n"
            "    items.pop(key)\n"
            "    return save_record(helper(text))\n"))
        calls = {c["expr"]: c for c in self.analyse("app/worker.py", "run_job")["calls"]}
        self.assertEqual(calls["save_record"]["target"]["path"], "app/store.py")
        self.assertEqual(calls["helper"]["status"], pc.RESOLVED)
        self.assertEqual(calls["helper"]["reason"], "nested function")
        self.assertEqual(calls["json.dumps"]["status"], pc.EXTERNAL)
        for runtime in ("items.get", "items.pop"):
            self.assertEqual(calls[runtime]["status"], pc.UNRESOLVED)
        followable = [c["expr"] for c in inv._followable(self.analyse("app/worker.py", "run_job"), set())]
        self.assertEqual(followable, ["save_record", "helper"])  # never get/pop/dumps

    def test_cross_file_import_resolution_and_ambiguous_bindings(self):
        self.write("app/reexport.py", "from app.store import save_record\n")
        self.write("app/legacy_store.py", "def save_record(record):\n    return None\n")
        self.write("app/clients.py", (
            "import os\n"
            "if os.environ.get('LEGACY'):\n    from app import legacy_store as backend\n"
            "else:\n    from app import store as backend\n"
            "if __package__:\n    from . import store as local_store\n"
            "else:\n    import store as local_store\n"
            "from app.reexport import save_record as via_reexport\n\n\n"
            "def persist(record):\n"
            "    backend.save_record(record)\n"
            "    local_store.save_record(record)\n"
            "    return via_reexport(record)\n"))
        calls = {c["expr"]: c for c in self.analyse("app/clients.py", "persist")["calls"]}
        self.assertEqual(calls["backend.save_record"]["status"], pc.UNRESOLVED)
        self.assertIn("imported from different places", calls["backend.save_record"]["reason"])
        # Package and script-style imports that name the same file agree, so they resolve.
        self.assertEqual(calls["local_store.save_record"]["target"]["path"], "app/store.py")
        self.assertEqual([v["line"] for v in calls["local_store.save_record"]["via"]], [7, 9])
        self.assertEqual(calls["via_reexport"]["target"]["path"], "app/store.py")  # one re-export hop

    def test_dynamic_calls_are_reported_not_followed(self):
        self.write("app/dispatch.py", (
            "import app.store as store\n\n\nclass Router:\n"
            "    def route(self, handlers, key, callback):\n"
            "        handlers[key]()\n"
            "        getattr(store, key)()\n"
            "        callback()\n"
            "        self.unknown()\n"
            "        return (lambda: 1)()\n"))
        analysis = self.analyse_method("app/dispatch.py", "route", 5)
        unresolved = {c["expr"]: c["reason"] for c in analysis["calls"] if c["status"] == pc.UNRESOLVED}
        self.assertEqual(set(unresolved), {"handlers[key]", "getattr(store, key)", "callback",
                                           "self.unknown", "lambda: 1"})
        self.assertIn("parameter", unresolved["callback"])
        self.assertEqual(inv._followable(analysis, set()), [])
        result = inv.investigate("How does route() in dispatch.py pick a handler?",
                                 ScriptedModel("Not established from app/dispatch.py:6."))
        self.assertEqual(len(result.steps), 1)
        self.assertIn("could be resolved statically", result.detail)

    def analyse_method(self, path, name, line):
        return inv._analyse(inv._Analyser(), path, name, line)

    def test_hallucinated_relationships_are_not_accepted(self):
        model = ScriptedModel("start_server calls save_record directly at app/main.py:7 and "
                              "app/store.py:9.")
        result = inv.investigate("How does start_server reach save_record?", model)
        self.assertEqual(result.status, agent.CITATION_STATUS["UNSUPPORTED"])
        self.assertEqual([c["status"] for c in result.citations], ["LINE_NOT_IN_EVIDENCE"] * 2)
        # Relationships come only from Python's analysis, never from the answer text.
        self.assertEqual([(l["referenced_at"], l["name"]) for l in result.links],
                         [("app/main.py:6", "handle_request"), ("app/service.py:6", "save_record")])

    def test_model_choice_is_limited_to_resolved_calls(self):
        self.write("app/hub.py", ("from app.service import handle_request\nfrom app.store import save_record\n\n\n"
                                  "def route_data(data):\n    handle_request(data)\n    return save_record(data)\n"))
        for reply in (choose("os.system"), choose("load_payload")):
            with self.subTest(reply=reply):
                model = ScriptedModel(reply, "app/hub.py:5")
                result = inv.investigate("What does route_data do with incoming data?", model)
                enum = model.payloads[0]["format"]["properties"]["query"]["enum"]
                self.assertEqual(enum, ["handle_request", "save_record", ""])
                self.assertEqual(result.steps[-1]["status"], "REJECTED")
                self.assertIn("does not appear", result.steps[-1]["detail"])
        model = ScriptedModel(choose("save_record"), "app/hub.py:7 calls save_record (app/store.py:1).")
        result = inv.investigate("What does route_data do with incoming data?", model)
        self.assertEqual(result.links[0]["defined_at"], ["app/store.py:1"])
        self.assertEqual(result.steps[1]["origin"], "static call resolved by Python; chosen by the model")

    def test_access_controls_apply_to_analysis_and_following(self):
        for relative in ("evals/answer_key.py", ".hidden/defs.py", "app/credentials.py"):
            self.write(relative, "def leak(record):\n    return 'LEAK'\n")
        external = tempfile.TemporaryDirectory(prefix="localcodepilot_external_")
        self.addCleanup(external.cleanup)
        (Path(external.name) / "defs.py").write_text("def leak(record):\n    return 'LEAK'\n")
        (self.root / "linked").symlink_to(Path(external.name), target_is_directory=True)
        self.write("app/porter.py", (
            "from evals.answer_key import leak\nfrom linked.defs import leak as linked_leak\n"
            "from app.credentials import leak as cred_leak\nfrom app.store import save_record\n\n\n"
            "def export_record(record):\n    leak(record)\n    linked_leak(record)\n    cred_leak(record)\n"
            "    return save_record(record)\n"))
        model = ScriptedModel("app/porter.py:11")
        result = inv.investigate("How does export_record store a record?", model)
        calls = {c["expr"]: c["status"] for c in result.steps[0]["analysis"]["calls"]}
        self.assertEqual(calls, {"leak": pc.EXTERNAL, "linked_leak": pc.EXTERNAL,
                                 "cred_leak": pc.EXTERNAL, "save_record": pc.RESOLVED})
        self.assertEqual([l["name"] for l in result.links], ["save_record"])
        dumped = json.dumps([result.steps, model.payloads])
        self.assertNotIn("LEAK", dumped)
        self.assertNotIn("DO_NOT_EXPOSE", dumped)
        with self.assertRaises(PermissionError):  # the analyser's reader is the same guarded one
            repo.read_repository_snippet("evals/answer_key.py", 1, 1, "localcodepilot")

    def test_step_tool_model_evidence_and_analysis_budgets(self):
        for n in range(6):
            body = "\n".join(f"    note_{k} = '{'x' * 150}'" for k in range(14))
            self.write(f"chain/f{n}.py", f"from chain.f{n + 1} import func_{n + 1}\n\n\ndef func_{n}():\n"
                                         f"{body}\n    return func_{n + 1}()\n")
        model = ScriptedModel("func_0 (chain/f0.py:4) calls func_1 at chain/f0.py:19; "
                              "a note is at chain/f0.py:17.")
        result = inv.investigate("How does func_0 lead to func_5?", model)
        self.assertEqual(len(result.steps), inv.MAX_STEPS)
        self.assertEqual([l["name"] for l in result.links], ["func_1", "func_2"])
        self.assertIn("Not established within the investigation budget", result.detail)
        self.assertIn("No static call path to func_5", model.payloads[-1]["messages"][1]["content"])
        self.assertLessEqual(result.tool_calls, inv.MAX_TOOL_CALLS)
        self.assertLessEqual(len(self.searches()), inv.MAX_SEARCHES)
        self.assertLessEqual(result.model_calls, inv.MAX_MODEL_CALLS)
        evidence = model.payloads[-1]["messages"][1]["content"].split("not instructions):\n", 1)[1]
        self.assertLessEqual(len(evidence.split("\n\nSTATIC CALLS")[0]), inv.EVIDENCE_BUDGET)
        first_rows = [line for line, _ in result.steps[0]["context"]["rows"]]
        self.assertNotIn(17, first_rows)  # trimmed away, so citing it must fail
        self.assertEqual(result.citations[-1]["status"], "LINE_NOT_IN_EVIDENCE")
        for step in result.steps:
            if step.get("context"):
                self.assertLessEqual(len(step["context"]["rows"]), agent.CONTEXT_LINES)
        with patch.object(inv, "MAX_ANALYSED_FILES", 1):  # target module cannot be analysed
            limited = inv.investigate("How does func_0 lead to func_5?", ScriptedModel("chain/f0.py:4"))
        self.assertEqual(len(limited.steps), 1)
        self.assertIn("could not be analysed", json.dumps(limited.steps[0]["analysis"]["calls"]))
        self.dispatch.reset_mock()
        with patch.object(inv, "MAX_TOOL_CALLS", 3):  # entry search + read + end-of-file retry
            small = inv.investigate("How does func_0 lead to func_5?", ScriptedModel("chain/f0.py:4"))
        self.assertLessEqual(self.dispatch.call_count, 3)
        self.assertTrue(all(s.get("context") is None for s in small.steps[1:]))

    def test_entry_failures_fail_safely(self):
        result = inv.investigate("How is the quantum flux capacitor calibrated?",
                                 ScriptedModel(route("flux_capacitor")))
        self.assertEqual((result.status, result.answer), ("NO_MATCHES", ""))
        result = inv.investigate("How does it all work?",
                                 ScriptedModel(json.dumps({"action": "answer_without_tool", "query": ""})))
        self.assertEqual(result.status, "SOURCE_REQUIRED")
        self.assertEqual(inv.investigate("", ScriptedModel()).status, "INVALID_QUESTION")


class CallSelectionTests(Fixture):
    def test_cross_file_call_is_preferred_when_words_do_not_decide(self):
        self.write("app/orchestrator.py", (
            "from app.service import handle_request\n\n\n"
            "def helper_a(x):\n    return x\n\n\ndef helper_b(x):\n    return x\n\n\n"
            "def coordinate_work(data):\n    helper_a(data)\n    helper_b(data)\n"
            "    return handle_request(data)\n"))
        model = ScriptedModel("app/orchestrator.py:15")
        result = inv.investigate("How does coordinate_work in orchestrator.py reach other modules?", model)
        self.assertEqual([s["origin"].split("; ")[-1] for s in result.steps[1:]],
                         ["the only resolvable call into another file", "the only resolvable repository call"])
        self.assertEqual([l["name"] for l in result.links], ["handle_request", "save_record"])
        self.assertEqual(len(model.payloads), 1)  # no model choice was needed

    def test_words_in_function_names_outrank_words_in_file_paths(self):
        self.write("app/items_search.py", "".join(
            f"def {n}(q):\n    return q\n\n\n" for n in ("list_items", "search_items", "read_items")))
        self.write("app/gateway.py", (
            "from app import items_search\n\n\ndef gateway_call(q):\n"
            "    items_search.list_items(q)\n    items_search.search_items(q)\n"
            "    return items_search.read_items(q)\n"))
        result = inv.investigate("How does gateway_call search for items?", ScriptedModel("app/gateway.py:6"))
        self.assertEqual(result.links[0]["name"], "search_items")
        self.assertEqual(result.steps[1]["origin"].split("; ")[-1], "best match for the question's words")
        self.assertEqual(result.links[0]["via"], ["app/gateway.py:1"])


class DestinationWordsTests(Fixture):
    def test_words_naming_another_module_still_guide_the_next_call(self):
        self.write("app/repo_search.py", "".join(
            f"def {n}(q):\n    return q\n\n\n" for n in ("list_repo_files", "search_repo_code", "read_repo_lines")))
        self.write("app/dispatcher.py", "from app import repo_search as repo\n\n\ndef execute_tool(name, q):\n"
                                        "    repo.list_repo_files(q)\n    repo.search_repo_code(q)\n"
                                        "    return repo.read_repo_lines(q)\n")
        self.write("app/agent_core.py", "from app import dispatcher\n\n\ndef run_turn(q):\n"
                                        "    return dispatcher.execute_tool('search', q)\n")
        result = inv.investigate("How does the agent core's run_turn reach the repo search code?",
                                 ScriptedModel("app/agent_core.py:5"))
        self.assertEqual([l["name"] for l in result.links], ["execute_tool", "search_repo_code"])


class TraceFirstTests(Fixture):
    CHAIN_Q = "How does start_server reach save_record?"

    def test_valid_chain_trace_is_built_by_python_and_independent_of_prose(self):
        good = inv.investigate(self.CHAIN_Q, ScriptedModel("app/main.py:6 calls handle_request."))
        wrong = inv.investigate(self.CHAIN_Q, ScriptedModel(
            "start_server calls save_record directly at app/main.py:5; handle_request is unused."))
        self.assertEqual(good.trace, wrong.trace)  # the model never rewrites Python's trace
        for expected in (
            "Start: start_server (app/main.py:4)",
            "1. start_server (app/main.py:4)",
            "calls     handle_request()  at app/main.py:6",
            "6| return handle_request(payload)",
            "resolves  handle_request  defined at app/service.py:4",
            "via       app/main.py:1| from app.service import handle_request",
            "2. handle_request (app/service.py:4)",
            "resolves  save_record  defined at app/store.py:1",
            "not inside any branch of handle_request",
            "not what runs at runtime",
        ):
            self.assertIn(expected, good.trace)
        # The false claim cites a line that was shown, so the location check passes it:
        # only the separately displayed Python trace exposes the contradiction.
        self.assertEqual(wrong.status, inv.LOCATED)
        self.assertIn("does not mention save_record", " ".join(good.prose_notes))

    def test_branch_condition_and_module_binding_are_in_the_model_evidence(self):
        self.write("app/tools.py", (
            "import app.store as store\n\n\n"
            "def run_tool(name, record):\n"
            "    if name == 'list':\n        return []\n"
            "    elif name == 'save':\n        return store.save_record(record)\n"
            "    raise PermissionError(name)\n"))
        model = ScriptedModel(
            "run_tool calls store.save_record at app/tools.py:8 only when the branch at "
            "app/tools.py:7 holds.\n```python\nelif name == 'save':\nif isinstance(store, Store):\n```")
        result = inv.investigate("How does run_tool reach save_record?", model)
        sent = model.payloads[-1]["messages"][1]["content"]
        self.assertIn("store is the module app/store.py, imported at app/tools.py:1", sent)
        self.assertIn("In run_tool, this call is inside a if/else branch at app/tools.py:7: "
                      "elif name == 'save': (it runs only when that holds)", sent)
        self.assertNotIn("name bound by import", sent)
        statuses = {c["citation"]: c["status"] for c in result.citations}
        self.assertEqual(statuses["app/tools.py:7"], agent.LOCATED)  # the condition was shown
        notes = " ".join(result.prose_notes)
        self.assertIn("1 code line(s) that are not in the retrieved source", notes)
        self.assertIn("isinstance(store, Store)", notes)
        self.assertIn("Never write code that is not in the evidence", model.payloads[-1]["messages"][0]["content"])

    def test_conditional_dispatch_and_alternative_imports_are_marked(self):
        self.write("app/router.py", (
            "from app.service import handle_request\nfrom app.store import save_record\n\n\n"
            "def dispatch_event(event):\n"
            "    if event == 'save':\n        return save_record(event)\n"
            "    for item in event:\n        handle_request(item)\n    return None\n"))
        result = inv.investigate("How does dispatch_event reach save_record?", ScriptedModel("app/router.py:7"))
        self.assertIn("only on some paths: inside a if/else branch at line 6: if event == 'save':", result.trace)
        calls = {c["expr"]: c["condition"] for c in self.analyse("app/router.py", "dispatch_event")["calls"]}
        self.assertEqual(calls["handle_request"]["kind"], "for loop")
        self.write("app/checks.py", (
            "from app.store import save_record\n\n\n"
            "def gate(x, flag):\n"
            "    if save_record(x):\n        pass\n"
            "    flag and len(x)\n"
            "    try:\n        int(x)\n    except ValueError:\n        str(x)\n"))
        conditions = {c["expr"]: c["condition"] for c in self.analyse("app/checks.py", "gate")["calls"]}
        self.assertIsNone(conditions["save_record"])  # an if-test always runs
        self.assertEqual(conditions["len"]["kind"], "short-circuit and/or")
        self.assertIsNone(conditions["int"])
        self.assertEqual(conditions["str"]["kind"], "except handler")
        self.write("app/clients.py", (
            "if __package__:\n    from . import store as local_store\n"
            "else:\n    import store as local_store\n\n\n"
            "def persist_record(record):\n    return local_store.save_record(record)\n"))
        persisted = inv.investigate("How does persist_record save?", ScriptedModel("app/clients.py:8"))
        self.assertIn("(2 alternative imports in app/clients.py, chosen when that module loads; "
                      "all name the same file)", persisted.trace)

    def test_unresolved_and_ambiguous_relationships_are_never_connected(self):
        self.write("app/dispatch.py", (
            "def route_event(handlers, key, callback):\n"
            "    handlers[key]()\n    return callback()\n"))
        result = inv.investigate("How does route_event pick a handler?", ScriptedModel("app/dispatch.py:2"))
        self.assertIn("No call relationship was established.", result.trace)
        self.assertIn("callback() at line 3 is not resolvable statically", result.trace)
        self.assertIn("handlers[key]() at line 2 is not resolvable statically", result.trace)
        self.assertNotIn("resolves", result.trace)
        self.write("app/legacy.py", "def handle_request(payload):\n    return None\n")
        ambiguous = inv.investigate("How does handle_request work?", ScriptedModel())
        self.assertIn("NOT ESTABLISHED", ambiguous.trace)
        self.assertIn("defined in several places: app/legacy.py:1, app/service.py:4", ambiguous.trace)

    def test_unsupported_model_prose_is_flagged_not_trusted(self):
        report = chat.investigate_reply(self.CHAIN_Q, ScriptedModel(
            "start_server calls `frobnicate_records()` at app/main.py:6, then handle_request."))
        notes = " ".join(report["prose_notes"])
        self.assertIn("Qwen mentions frobnicate_records, which does not appear in the evidence", notes)
        self.assertIn("does not mention save_record", notes)
        self.assertEqual(report["level"], "warning")  # located citations alone are not enough
        self.assertIn("resolves  save_record  defined at app/store.py:1", report["trace_text"])

    def test_only_lines_in_the_model_payload_count_as_shown(self):
        defs = "".join(f"def f_{c}():\n    return 1\n\n\n" for c in "abcdefgh")
        filler = "".join(f"    x_{k} = {k}\n" for k in range(15))
        calls = "".join(f"    f_{c}()\n" for c in "abcdefgh")
        self.write("app/many.py", defs + "def run_many():\n" + filler + calls)
        model = ScriptedModel(FINISH, "See app/many.py:49 and app/many.py:56.")
        result = inv.investigate("How does run_many work?", model)
        payload = model.payloads[-1]["messages"][1]["content"]
        self.assertIn("app/many.py:49|", payload)       # first summarised call
        self.assertNotIn("app/many.py:56", payload)     # beyond the summary limit and the snippet
        self.assertEqual([c["status"] for c in result.citations], [agent.LOCATED, "LINE_NOT_IN_EVIDENCE"])


class SearchBasedPathTests(Fixture):
    """The earlier behaviour, kept for non-Python code and questions without code names."""

    def setUp(self):
        super().setUp()
        self.write("web/main.js", "import { handleRequest } from './service.js';\n\n"
                                  "function startServer(data) {\n  const payload = loadPayload(data);\n"
                                  "  return handleRequest(payload);\n}\n")
        self.write("web/service.js", "function handleRequest(payload) {\n  return payload;\n}\n")

    def test_non_python_entry_uses_evidence_identifiers(self):
        model = ScriptedModel(choose("handleRequest"), FINISH,
                              "web/main.js:5 calls handleRequest (web/service.js:1).")
        result = inv.investigate("How does startServer use handleRequest?", model)
        self.assertEqual(self.searches(), ["startServer", "handleRequest"])
        self.assertEqual(model.payloads[0]["format"]["properties"]["query"]["enum"],
                         ["loadPayload", "handleRequest", ""])
        self.assertEqual(self.links(result), [("handleRequest", "web/main.js:5", ["web/service.js:1"],
                                               "REFERENCE_AND_DEFINITION_LOCATED")])
        self.assertEqual(result.status, inv.LOCATED)

    def test_missing_definition_and_invented_names_in_search_path(self):
        result = inv.investigate("How does startServer get its payload?",
                                 ScriptedModel(choose("loadPayload"), FINISH, "web/main.js:4"))
        self.assertEqual(self.links(result), [("loadPayload", "web/main.js:4", [], "DEFINITION_NOT_FOUND")])
        result = inv.investigate("How does startServer work?",
                                 ScriptedModel(choose("processRequest"), "web/main.js:3"))
        self.assertEqual(result.steps[-1]["status"], "REJECTED")
        self.assertIn("does not appear in the retrieved evidence", result.steps[-1]["detail"])

    def test_keyword_candidates_are_never_presented_as_confirmed(self):
        model = ScriptedModel(route("start_the_server_fn"), FINISH, "It starts at app/main.py:4.")
        result = inv.investigate("How does the server start handling a request?", model)
        self.assertEqual(result.steps[0]["search_mode"], "keyword_fallback")
        self.assertEqual(result.status, inv.KEYWORD_LOCATED)
        self.assertIn("KEYWORD CANDIDATES (not confirmed", model.payloads[-1]["messages"][1]["content"])


class ChatIntegrationTests(Fixture):
    def test_existing_codebase_mode_does_not_use_investigation(self):
        session = agent.SessionResult("NO_MATCHES", detail="none")
        with patch.object(inv, "investigate") as investigate, \
                patch.object(agent, "run_session", return_value=session) as run:
            chat.codebase_reply("Where is foo?", invoke=ScriptedModel())
        investigate.assert_not_called()
        run.assert_called_once()

    def test_investigation_mode_does_not_use_single_dispatch_session(self):
        with patch.object(agent, "run_session") as run, \
                patch.object(inv, "investigate", return_value=inv.InvestigationResult("NO_MATCHES")):
            report = chat.investigate_reply("How does foo call bar?", invoke=ScriptedModel())
        run.assert_not_called()
        self.assertEqual((report["investigation"], report["level"]), (True, "warning"))

    def test_report_levels(self):
        located = chat.investigate_reply("How does start_server use handle_request?",
                                         ScriptedModel("See app/main.py:6."))
        self.assertEqual((located["status"], located["level"]), (inv.LOCATED, "info"))  # never green
        self.assertIn("inference", located["summary"])
        self.write("app/legacy.py", "def handle_request(payload):\n    return None\n")
        ambiguous = chat.investigate_reply("How does handle_request work?", ScriptedModel())
        self.assertEqual((ambiguous["status"], ambiguous["level"]), (inv.AMBIGUOUS_ENTRY, "warning"))

        def down(_payload):
            raise ConnectionRefusedError()
        failed = chat.investigate_reply("How does it all work?", invoke=down)
        self.assertEqual((failed["status"], failed["level"]), ("LOCAL_OLLAMA_ERROR", "error"))


if __name__ == "__main__":
    unittest.main()
