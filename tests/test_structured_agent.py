"""Offline Phase 4A.3 tests; zero Ollama calls or project file changes."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import agent_readonly as existing_agent
from tools import repository_search as repo
from tools import chat_service as chat
from tools import structured_agent as structured


class FakeOllama:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.payloads = []

    def __call__(self, payload):
        self.payloads.append(payload)
        return {"message": {"content": next(self.replies)}}


def proposal(action, query):
    return json.dumps({"action": action, "query": query})


class StructuredAgentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="localcodepilot_phase4a3_")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / "src").mkdir()
        (root / "src" / "client.py").write_text(
            "from urllib.request import urlopen\n"
            "def call_ollama():\n"
            "    return urlopen('http://127.0.0.1')\n", encoding="utf-8",
        )
        (root / ".env").write_text("API_KEY=DO_NOT_EXPOSE\n", encoding="utf-8")
        patched = patch.dict(repo.REPOSITORIES, {"localcodepilot": root}, clear=True)
        patched.start()
        self.addCleanup(patched.stop)

    def test_model_proposes_search_and_python_executes_it(self):
        fake = FakeOllama(proposal("search_repository_code", "urlopen"),
                          "The call occurs in src/client.py:3.")
        result = structured.run_session("Which file calls urlopen?", fake)
        self.assertEqual(result.status, "ANSWER_WITH_SEARCH_EVIDENCE_NOT_FACT_CHECKED")
        self.assertEqual(len(fake.payloads), 2)
        self.assertEqual(fake.payloads[0]["format"], structured.PROPOSAL_SCHEMA)
        self.assertNotIn("format", fake.payloads[1])
        self.assertEqual(result.evidence["matches"][1]["line"], 3)
        self.assertIn("src/client.py", fake.payloads[1]["messages"][1]["content"])

    def test_general_knowledge_without_tool(self):
        fake = FakeOllama(proposal("answer_without_tool", ""), "4")
        result = structured.run_session("What is 2 + 2?", fake)
        self.assertEqual(result.status, "GENERAL_ANSWER_NOT_SOURCE_GROUNDED")
        self.assertEqual(result.answer, "4")
        self.assertIsNone(result.evidence)
        self.assertEqual(len(fake.payloads), 2)

    def test_wrong_no_tool_rejected_for_repository_question(self):
        fake = FakeOllama(proposal("answer_without_tool", ""))
        result = structured.run_session("Which file calls urlopen?", fake)
        self.assertEqual(result.status, "SOURCE_REQUIRED")
        self.assertEqual(len(fake.payloads), 1)

    def test_source_required_flag_overrides_narrow_heuristics(self):
        fake = FakeOllama(proposal("answer_without_tool", ""))
        result = structured.run_session("Explain its architecture.", fake, require_source=True)
        self.assertEqual(result.status, "SOURCE_REQUIRED")

    def test_no_matches_not_claimed_as_answer(self):
        fake = FakeOllama(proposal("search_repository_code", "completely_absent_name"))
        result = structured.run_session("Find completely_absent_name", fake)
        self.assertEqual(result.status, "NO_MATCHES")
        self.assertEqual(len(fake.payloads), 1)
        self.assertEqual(result.evidence["matches"], [])

    def test_malformed_plain_json_fence_is_not_executed(self):
        fake = FakeOllama('```json\n' + proposal("search_repository_code", "urlopen") + '\n```')
        with patch.object(existing_agent, "execute_approved_tool") as execute:
            result = structured.run_session("Where is urlopen?", fake)
            self.assertEqual(result.status, "PROPOSAL_REJECTED")
            execute.assert_not_called()

    def test_unknown_tool_is_rejected_without_dispatch(self):
        fake = FakeOllama(proposal("run_shell", "rm -rf /"))
        with patch.object(existing_agent, "execute_approved_tool") as execute:
            result = structured.run_session("Find some code", fake)
            self.assertEqual(result.status, "PROPOSAL_REJECTED")
            execute.assert_not_called()

    def test_bad_schema_shape_and_types_rejected(self):
        bad = [
            '{}', '[]', '{"action":123,"query":"urlopen"}',
            '{"action":"search_repository_code","query":{"value":"urlopen"}}',
            '{"action":"search_repository_code","query":"urlopen","repository":"other"}',
            proposal("answer_without_tool", "urlopen"),
            proposal("search_repository_code", ""),
            proposal("search_repository_code", "a" * 101),
            proposal("search_repository_code", "hello\nworld"),
        ]
        for raw in bad:
            with self.subTest(raw=raw), patch.object(existing_agent, "execute_approved_tool") as execute:
                result = structured.run_session("Find urlopen", FakeOllama(raw))
                self.assertEqual(result.status, "PROPOSAL_REJECTED")
                execute.assert_not_called()

    def test_access_control_still_comes_from_dispatcher(self):
        fake = FakeOllama(proposal("search_repository_code", ".env"))
        result = structured.run_session("Find .env", fake)
        self.assertEqual(result.status, "NO_MATCHES")
        self.assertNotIn("DO_NOT_EXPOSE", json.dumps(result.evidence))

    def test_tool_result_not_oversized_beyond_existing_dispatcher_budget(self):
        fake = FakeOllama(proposal("search_repository_code", "urlopen"))
        with patch.object(existing_agent, "execute_approved_tool", side_effect=ValueError("too large")):
            result = structured.run_session("Find urlopen", fake)
            self.assertEqual(result.status, "TOOL_REJECTED")
            self.assertEqual(len(fake.payloads), 1)

    def test_bad_model_response_is_flagged(self):
        fake = FakeOllama(proposal("search_repository_code", "urlopen"), "")
        result = structured.run_session("Find urlopen", fake)
        self.assertEqual(result.status, "MODEL_RESPONSE_INVALID")
        self.assertIsNotNone(result.evidence)

    def test_invalid_question_has_no_model_calls(self):
        fake = FakeOllama()
        for question in ("", "x" * 501):
            with self.subTest(question=question[:4]):
                result = structured.run_session(question, fake)
                self.assertEqual(result.status, "INVALID_QUESTION")
        self.assertEqual(fake.payloads, [])

    def test_source_cues_do_not_match_general_math(self):
        self.assertFalse(structured.source_required("What is 2 + 2?"))
        self.assertTrue(structured.source_required("Which file calls urlopen?"))
        self.assertTrue(structured.source_required("Explain model_client.py"))

    def test_dispatch_is_one_call_and_cannot_change_repository(self):
        fake = FakeOllama(proposal("search_repository_code", "urlopen"), "Found it")
        with patch.object(existing_agent, "execute_approved_tool", wraps=existing_agent.execute_approved_tool) as call:
            structured.run_session("Find urlopen", fake)
            call.assert_called_once_with("search_repository_code", {"query": "urlopen", "limit": 8})

    def test_empty_or_malformed_ollama_response(self):
        for response in ({}, {"message": {}}, {"message": {"content": None}}):
            with self.subTest(response=response):
                result = structured.run_session("Find urlopen", lambda _: response)
                self.assertEqual(result.status, "PROPOSAL_REJECTED")

    # ---- Citation locations checked against retrieved evidence ----
    # Fixture search "urlopen" retrieves src/client.py lines 1 and 3, not line 2.

    def _answer(self, text):
        fake = FakeOllama(proposal("search_repository_code", "urlopen"), text)
        return structured.run_session("Which file calls urlopen?", fake)

    def test_correct_citations_located_but_not_fact_checked(self):
        for answer in ("The call is at src/client.py:3.", "See line 3 of src/client.py.",
                       "client.py line 3 calls it.", "src/client.py#L3"):
            with self.subTest(answer=answer):
                result = self._answer(answer)
                self.assertEqual(result.status, "ANSWER_WITH_SEARCH_EVIDENCE_NOT_FACT_CHECKED")
                self.assertEqual([c["status"] for c in result.citations],
                                 ["LOCATED_IN_EVIDENCE_NOT_FACT_CHECKED"])
                self.assertEqual(result.citations[0]["path"], "src/client.py")
        # A located citation is not semantic proof: a false claim citing a real,
        # retrieved line still only earns the NOT_FACT_CHECKED label.
        false_claim = self._answer("src/client.py:3 deletes every file on disk.")
        self.assertEqual(false_claim.status, "ANSWER_WITH_SEARCH_EVIDENCE_NOT_FACT_CHECKED")

    def test_missing_citations_are_downgraded(self):
        for answer in ("It calls urlopen somewhere in the project.", "It is in src/client.py."):
            with self.subTest(answer=answer):
                result = self._answer(answer)
                self.assertEqual(result.status, "ANSWER_CITATIONS_MISSING_NOT_GROUNDED")
                self.assertEqual(result.answer, answer)  # kept for human review
                self.assertIsNotNone(result.evidence)

    def test_incorrect_citations_are_downgraded(self):
        # Search-only evidence: with context expansion, this 3-line file is shown
        # in full (see the context tests below), so line 2 would be legitimately seen.
        no_context = patch.object(structured, "add_source_context", side_effect=lambda e: e)
        no_context.start()
        self.addCleanup(no_context.stop)
        cases = {
            "src/client.py:2": "LINE_NOT_IN_EVIDENCE",     # real line, never retrieved
            "src/client.py:1-3": "LINE_NOT_IN_EVIDENCE",   # range includes line 2
            "model_client.py:37": "PATH_NOT_IN_EVIDENCE",  # file never retrieved
            "src/client.py:0": "INVALID_RANGE",
            "src/client.py:3-1": "INVALID_RANGE",
            "src/client.py:1-40": "INVALID_RANGE",
        }
        for citation, expected in cases.items():
            with self.subTest(citation=citation):
                result = self._answer(f"See {citation}.")
                self.assertEqual(result.status, "ANSWER_CITATIONS_UNSUPPORTED_NOT_GROUNDED")
                self.assertEqual([c["status"] for c in result.citations], [expected])

    def test_one_unsupported_citation_downgrades_whole_answer(self):
        result = self._answer("Called at src/client.py:3, also in model_client.py:37.")
        self.assertEqual(result.status, "ANSWER_CITATIONS_UNSUPPORTED_NOT_GROUNDED")
        self.assertEqual([c["status"] for c in result.citations],
                         ["LOCATED_IN_EVIDENCE_NOT_FACT_CHECKED", "PATH_NOT_IN_EVIDENCE"])

    def test_ambiguous_citations_are_downgraded(self):
        bare = self._answer("The call is on line 3.")
        self.assertEqual(bare.status, "ANSWER_CITATIONS_UNSUPPORTED_NOT_GROUNDED")
        self.assertEqual(bare.citations[0]["status"], "AMBIGUOUS_NO_PATH")

        evidence = {"matches": [
            {"path": "src/client.py", "line": 3, "kind": "content", "text": "a"},
            {"path": "tests/client.py", "line": 3, "kind": "content", "text": "b"},
        ]}
        verdict, citations = structured.check_citations("See client.py:3.", evidence)
        self.assertEqual(verdict, "UNSUPPORTED")
        self.assertEqual(citations[0]["status"], "AMBIGUOUS_PATH")
        self.assertEqual(structured.check_citations("See tests/client.py:3.", evidence)[0],
                         "LOCATED")

    def test_citation_check_ignores_malformed_evidence_entries(self):
        evidence = {"matches": [
            "junk", {"path": "src/client.py", "line": "3", "kind": "content"},
            {"path": "src/client.py", "line": 3, "kind": "filename"},
        ]}
        verdict, citations = structured.check_citations("src/client.py:3", evidence)
        self.assertEqual(verdict, "UNSUPPORTED")
        self.assertEqual(citations[0]["status"], "LINE_NOT_IN_EVIDENCE")

    def test_general_answers_are_not_citation_checked(self):
        fake = FakeOllama(proposal("answer_without_tool", ""), "A tuple is immutable; see line 3.")
        result = structured.run_session("In general Python, what is a tuple?", fake)
        self.assertEqual(result.status, "GENERAL_ANSWER_NOT_SOURCE_GROUNDED")
        self.assertIsNone(result.citations)

    def test_display_separates_location_check_from_fact_check(self):
        import io
        from contextlib import redirect_stdout
        for answer, expected in (("src/client.py:3", "the explanation is NOT fact-checked"),
                                 ("line 3", "NOT SOURCE-GROUNDED")):
            with self.subTest(answer=answer):
                buffer = io.StringIO()
                with redirect_stdout(buffer):
                    structured.display(self._answer(answer))
                self.assertIn(expected, buffer.getvalue())

    # ---- Line lists and connector phrases seen in the live benchmark run ----

    @staticmethod
    def _evidence(*locations):
        return {"matches": [{"path": p, "line": n, "kind": "content", "text": "x"}
                            for p, n in locations]}

    def _statuses(self, answer, evidence):
        verdict, citations = structured.check_citations(answer, evidence)
        return verdict, [(c["path"], c["start"], c["status"]) for c in citations
                         if c["start"] is not None]

    def test_live_s05_s08_file_then_line_phrasing_is_associated(self):
        located = structured.LOCATED
        evidence = self._evidence(("tools/agent_readonly.py", 107), ("tools/agent_readonly.py", 193),
                                  ("model_client.py", 15))
        both = [("tools/agent_readonly.py", 107, located), ("tools/agent_readonly.py", 193, located)]
        for answer, expected in (
            # Verbatim live S05 and S08 answers (previously AMBIGUOUS_NO_PATH).
            ("The read-only agent checks and executes approved tool names in the "
             "`execute_approved_tool` function within the `agent_readonly.py` file, "
             "specifically on lines 107 and 193.", both),
            ("In the file `model_client.py`, the line 15 contains the code that raises "
             "a `ValueError` if an empty prompt is provided.", [("model_client.py", 15, located)]),
            ("agent_readonly.py, lines 107 and 193", both),
            ("in agent_readonly.py, specifically on lines 107, 193", both),
            ("in model_client.py, at line 15", [("model_client.py", 15, located)]),
            ("lines 107 and 193 of agent_readonly.py", both),
        ):
            with self.subTest(answer=answer[:50]):
                self.assertEqual(self._statuses(answer, evidence), ("LOCATED", expected))

    def test_live_s10_every_listed_line_is_checked_per_file(self):
        evidence = self._evidence(
            ("model_client.py", 44), ("tools/agent_readonly.py", 173), ("tools/agent_readonly.py", 178),
            ("tools/structured_agent.py", 226), ("tools/structured_agent.py", 303),
            ("tools/structured_agent.py", 339), ("tools/structured_agent.py", 220))
        live_answer = ("1. `model_client.py` at line 44\n"
                       "2. `tools/agent_readonly.py` at lines 173, 178, and 339\n"
                       "3. `tools/structured_agent.py` at lines 226, 303, and 339\n"
                       "4. `tools/structured_agent.py` at line 220")
        verdict, records = self._statuses(live_answer, evidence)
        self.assertEqual(verdict, "UNSUPPORTED")  # previously passed as LOCATED
        bad = [(p, n) for p, n, status in records if status != structured.LOCATED]
        # Line 339 is retrieved for structured_agent.py but NOT for agent_readonly.py.
        self.assertEqual(bad, [("tools/agent_readonly.py", 339)])
        self.assertEqual(len(records), 8)  # 1 + 3 + 3 + 1 cited lines, none dropped
        fixed = live_answer.replace("173, 178, and 339", "173 and 178")
        self.assertEqual(self._statuses(fixed, evidence)[0], "LOCATED")

    def test_mixed_valid_and_invalid_listed_lines_downgrade_the_answer(self):
        evidence = self._evidence(("tools/agent_readonly.py", 107), ("tools/agent_readonly.py", 193))
        for answer, bad_status in (
            ("tools/agent_readonly.py, lines 107 and 999", "LINE_NOT_IN_EVIDENCE"),
            # Line 1 exists in the real file, but was not in the retrieved evidence.
            ("tools/agent_readonly.py, lines 107, 193 and 1", "LINE_NOT_IN_EVIDENCE"),
            ("tools/agent_readonly.py, lines 107 and 0", "INVALID_RANGE"),
            ("tools/agent_readonly.py, lines 107 and 150-193", "INVALID_RANGE"),
            # Too far from the path to be associated: never silently attached.
            ("agent_readonly.py handles dispatch; it starts at line 107", "AMBIGUOUS_NO_PATH"),
        ):
            with self.subTest(answer=answer):
                verdict, records = self._statuses(answer, evidence)
                self.assertEqual(verdict, "UNSUPPORTED")
                self.assertIn(bad_status, [status for _, _, status in records])

    def test_line_lists_are_parsed_in_bounded_time(self):
        import time
        for answer in ("a.py lines " + "1, " * 1300, "line 1 and " * 360, "a.py, the " * 400):
            started = time.perf_counter()
            structured.check_citations(answer[:structured.MAX_ANSWER_CHARS], self._evidence(("a.py", 1)))
            self.assertLess(time.perf_counter() - started, 0.5)

    # ---- Keyword fallback after an exact search finds nothing ----
    # "invoke_ollama_client" is an invented identifier: no exact match exists.
    # The question's words "Ollama" + "called" match src/client.py line 2 only.

    FALLBACK_QUESTION = "Where is Ollama called?"

    def _fallback(self, answer, query="invoke_ollama_client"):
        fake = FakeOllama(proposal("search_repository_code", query), answer)
        return structured.run_session(self.FALLBACK_QUESTION, fake), fake

    def test_exact_hit_never_runs_keyword_fallback(self):
        with patch.object(repo, "search_repository_terms") as fallback:
            result = self._answer("src/client.py:3")
        fallback.assert_not_called()
        self.assertEqual(result.status, "ANSWER_WITH_SEARCH_EVIDENCE_NOT_FACT_CHECKED")
        self.assertNotIn("search_mode", result.evidence)

    def test_zero_exact_matches_recover_labelled_keyword_candidates(self):
        result, fake = self._fallback("It is defined at src/client.py:2.")
        self.assertEqual(result.status, structured.FALLBACK_LOCATED)
        self.assertNotEqual(result.status, structured.CITATION_STATUS["LOCATED"])
        self.assertEqual(result.evidence["search_mode"], "keyword_fallback")
        self.assertEqual(result.evidence["exact_query"], "invoke_ollama_client")
        self.assertEqual([(m["path"], m["line"], m["match_type"]) for m in result.evidence["matches"]],
                         [("src/client.py", 2, "keyword_fallback")])
        # The model is told these are candidates, not answers; still one search, two calls.
        self.assertEqual(len(fake.payloads), 2)
        self.assertIn("CANDIDATE locations, not confirmed answers", fake.payloads[1]["messages"][1]["content"])
        self.assertNotIn("DO_NOT_EXPOSE", json.dumps(result.evidence))

    def test_fallback_answers_still_get_citation_location_checks(self):
        # Search-only evidence (context expansion would show line 3 of this tiny file).
        no_context = patch.object(structured, "add_source_context", side_effect=lambda e: e)
        no_context.start()
        self.addCleanup(no_context.stop)
        for answer, status in (
            ("See src/client.py:3.", "ANSWER_CITATIONS_UNSUPPORTED_NOT_GROUNDED"),  # not a candidate
            ("It is probably in the client module.", "ANSWER_CITATIONS_MISSING_NOT_GROUNDED"),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(self._fallback(answer)[0].status, status)

    def test_no_candidates_from_either_search_is_no_matches(self):
        fake = FakeOllama(proposal("search_repository_code", "flux_capacitor"))
        result = structured.run_session("How is the quantum flux capacitor calibrated?", fake)
        self.assertEqual(result.status, "NO_MATCHES")
        self.assertEqual(len(fake.payloads), 1)
        self.assertEqual(result.evidence["matches"], [])
        self.assertEqual(result.evidence["keyword_fallback"]["matches_found"], 0)

    def test_fallback_uses_fixed_repository_limit_and_result_budget(self):
        with patch.object(repo, "search_repository_terms", wraps=repo.search_repository_terms) as call:
            self._fallback("src/client.py:2")
        call.assert_called_once_with(self.FALLBACK_QUESTION, "invoke_ollama_client",
                                     repository="localcodepilot", limit=8)
        bulky = {"terms": ["a", "b"], "truncated": False, "scan_complete": True, "matches": [
            {"path": "src/client.py", "line": n, "kind": "content", "text": "x" * 600,
             "match_type": "keyword_fallback", "matched_terms": ["a", "b"]} for n in range(1, 9)]}
        with patch.object(repo, "search_repository_terms", return_value=bulky):
            evidence = structured.keyword_fallback("q", "")
        self.assertLessEqual(len(json.dumps(evidence, ensure_ascii=False)),
                             existing_agent.MAX_TOOL_RESULT_CHARS)
        self.assertTrue(evidence["truncated"])
        self.assertEqual([m["line"] for m in evidence["matches"]],
                         list(range(1, len(evidence["matches"]) + 1)))  # lowest ranks dropped

    def test_display_labels_keyword_candidates(self):
        import io
        from contextlib import redirect_stdout
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            structured.display(self._fallback("src/client.py:2")[0])
        self.assertIn("KEYWORD FALLBACK CANDIDATES (not confirmed answers)", buffer.getvalue())
        self.assertIn("neither their relevance nor the explanation is verified", buffer.getvalue())

    # ---- Bounded surrounding source context around the top matches ----
    # src/service.py: build_schema is DEFINED at line 3 and USED at line 32.

    SERVICE = (["import json", "", "def build_schema():",
                "    fields = {'name': 'string'}",
                "    return {'type': 'object', 'fields': fields}"]
               + [f"# filler {n}" for n in range(6, 31)]
               + ["def send(payload):", "    body = build_schema()", "    return json.dumps(body)"])

    def _write(self, relative, text):
        path = repo.REPOSITORIES["localcodepilot"] / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def _service_session(self, answer="No citation."):
        self._write("src/service.py", "\n".join(self.SERVICE) + "\n")
        fake = FakeOllama(proposal("search_repository_code", "build_schema"), answer)
        return structured.run_session("Where is build_schema defined and used?", fake), fake

    @staticmethod
    def _rows(item):
        return [(int(n), text) for n, text in
                (row.split("| ", 1) for row in item["text"].split("\n"))]

    def test_context_returns_surrounding_lines_with_original_numbers(self):
        result, fake = self._service_session()
        searched = repo.search_repository_code("build_schema", "localcodepilot", limit=8)
        self.assertEqual(result.evidence["matches"], searched["matches"])  # search unchanged
        spans = [(c["path"], c["anchor_line"], c["start_line"], c["end_line"])
                 for c in result.evidence["context"]]
        # 4 lines before each match; the second window is clipped at end of file.
        self.assertEqual(spans, [("src/service.py", 3, 1, 20), ("src/service.py", 32, 28, 33)])
        for item in result.evidence["context"]:
            rows = self._rows(item)
            self.assertLessEqual(len(rows), structured.CONTEXT_LINES)
            self.assertEqual(rows, [(n, self.SERVICE[n - 1]) for n in range(item["start_line"],
                                                                         item["end_line"] + 1)])
        sent = fake.payloads[1]["messages"][1]["content"]
        self.assertIn("not proof that any explanation is correct", sent)
        self.assertIn("31| def send(payload):", sent)

    def test_context_distinguishes_definition_from_usage(self):
        result, _ = self._service_session()
        definition, usage = (dict(self._rows(c)) for c in result.evidence["context"])
        # The definition's snippet shows its body; the usage's shows its enclosing function.
        self.assertTrue(definition[3].startswith("def build_schema"))
        self.assertIn("return {'type': 'object'", definition[5])
        self.assertEqual(usage[31], "def send(payload):")
        self.assertIn("build_schema()", usage[32])

    def test_citations_are_checked_against_the_context_actually_shown(self):
        for answer, statuses, overall in (
            ("Defined at src/service.py:3.", [structured.LOCATED], "ANSWER_WITH_SEARCH_EVIDENCE_NOT_FACT_CHECKED"),
            ("The body is src/service.py:4-5.", [structured.CONTEXT_LOCATED], "ANSWER_WITH_SEARCH_EVIDENCE_NOT_FACT_CHECKED"),
            ("See src/service.py:3-5 and src/service.py:31.",
             [structured.CONTEXT_LOCATED] * 2, "ANSWER_WITH_SEARCH_EVIDENCE_NOT_FACT_CHECKED"),
            # Line 24 exists in the file but lies between the two snippets: not shown.
            ("See src/service.py:3 and src/service.py:24.",
             [structured.LOCATED, "LINE_NOT_IN_EVIDENCE"], "ANSWER_CITATIONS_UNSUPPORTED_NOT_GROUNDED"),
        ):
            with self.subTest(answer=answer):
                result, _ = self._service_session(answer)
                self.assertEqual([c["status"] for c in result.citations], statuses)
                self.assertEqual(result.status, overall)
        # A snippet trimmed to fit the budget no longer covers its trimmed lines.
        with patch.object(existing_agent, "MAX_TOOL_RESULT_CHARS", 1000):
            shown = self._service_session()[0].evidence["context"][0]
            self.assertLess(shown["end_line"], 20)  # trimmed to fit
            for line, status in ((shown["end_line"], structured.CONTEXT_LOCATED),
                                 (shown["end_line"] + 1, "LINE_NOT_IN_EVIDENCE")):
                result, _ = self._service_session(f"See src/service.py:{line}.")
                self.assertEqual(result.citations[0]["status"], status)

    def test_context_cannot_read_excluded_or_disallowed_files(self):
        root = repo.REPOSITORIES["localcodepilot"]
        for relative in ("evals/answer_key.py", ".hidden/defs.py", "src/credentials.py",
                         "node_modules/pkg.py"):
            self._write(relative, "def secret():\n    return 'LEAK'\n")
        external = tempfile.TemporaryDirectory(prefix="localcodepilot_external_")
        self.addCleanup(external.cleanup)
        (Path(external.name) / "linked.py").write_text("def secret():\n    return 'LEAK'\n")
        (root / "src" / "linked.py").symlink_to(Path(external.name) / "linked.py")
        paths = ["evals/answer_key.py", "EVALS/answer_key.py", ".hidden/defs.py", ".env",
                 "src/credentials.py", "node_modules/pkg.py", "src/linked.py",
                 "../outside.py", "/etc/passwd"]
        for path in paths:
            with self.subTest(path=path):
                forged = {"matches": [{"path": path, "line": 1, "kind": "content", "text": ""}]}
                self.assertIs(structured.add_source_context(forged), forged)  # nothing added
        forged = {"matches": [{"path": p, "line": 1, "kind": "content", "text": ""} for p in paths]}
        forged["matches"].append({"path": "src/client.py", "line": 2, "kind": "content", "text": ""})
        with patch.object(repo, "read_repository_snippet", wraps=repo.read_repository_snippet) as read:
            expanded = structured.add_source_context(forged)
        self.assertEqual(read.call_count, structured.CONTEXT_MAX_READS)  # attempts are bounded
        self.assertNotIn("context", expanded)  # the valid match was beyond the read budget
        allowed = {"matches": forged["matches"][:2] + forged["matches"][-1:]}
        expanded = structured.add_source_context(allowed)
        self.assertEqual([c["path"] for c in expanded["context"]], ["src/client.py"])
        self.assertNotIn("LEAK", json.dumps(expanded))
        self.assertNotIn("DO_NOT_EXPOSE", json.dumps(expanded))

    def test_weak_matches_are_omitted_before_the_best_context_is_cut(self):
        self._write("src/best.py", "\n".join(f"best_line_{n} = '{'b' * 90}'" for n in range(1, 41)))
        match = lambda path, line, text="": {"path": path, "line": line, "kind": "content", "text": text}
        weak = [match(f"src/weak{i}.py", 1, "w" * 230) for i in range(8)]
        evidence = {"matches": [match("src/best.py", 10)] + weak}
        expanded = structured.add_source_context(evidence)
        best = expanded["context"][0]
        self.assertEqual((best["path"], best["start_line"], best["end_line"]), ("src/best.py", 6, 25))
        self.assertGreaterEqual(len(expanded["matches"]), structured.CONTEXT_KEEP_MATCHES)
        self.assertEqual(expanded["matches"][0]["path"], "src/best.py")  # best match kept
        self.assertEqual(expanded["matches_omitted_for_context"], len(evidence["matches"]) - len(expanded["matches"]))
        self.assertTrue(expanded["truncated"])
        self.assertLessEqual(len(json.dumps(expanded, ensure_ascii=True)), existing_agent.MAX_TOOL_RESULT_CHARS)
        self.assertEqual(len(evidence["matches"]), 9)  # the input is not modified

    def test_code_not_in_the_evidence_is_flagged_and_copied_code_is_not(self):
        fake = FakeOllama(
            proposal("search_repository_code", "call_ollama"),
            "call_ollama is at src/client.py:2.\n```python\n2| def call_ollama():\n"
            "3|     return urlopen('http://127.0.0.1')\n4|     if not prompt:\n"
            "5|         raise ApiError(422, 'Empty prompt.')\n```")
        result = structured.run_session("Where is call_ollama defined?", fake)
        self.assertEqual(len(result.notes), 1)
        self.assertIn("2 code line(s) that are not in the retrieved source", result.notes[0])
        self.assertIn("if not prompt:", result.notes[0])
        report = chat.codebase_reply("Where is call_ollama defined?", FakeOllama(
            proposal("search_repository_code", "call_ollama"),
            "See src/client.py:2.\n```python\ndef call_ollama():\n    return urlopen('http://127.0.0.1')\n```"))
        self.assertEqual(report["notes"], [])  # exact copies of shown lines are fine
        flagged = chat.codebase_reply("Where is call_ollama defined?", FakeOllama(
            proposal("search_repository_code", "call_ollama"),
            "See src/client.py:2.\n```python\ndef call_ollama(prompt):\n    return None\n```"))
        self.assertEqual(flagged["level"], "warning")  # a location check alone is not enough
        self.assertEqual(len(flagged["notes"]), 1)

    def test_context_snippet_count_overlap_and_size_limits(self):
        for name in ("a", "b", "c"):
            self._write(f"src/{name}.py", "\n".join(f"{name}_line_{n} = {n}" for n in range(1, 61)))
        match = lambda path, line: {"path": path, "line": line, "kind": "content", "text": ""}
        evidence = {"matches": [match("src/a.py", 30), match("src/a.py", 35),  # overlaps
                                match("src/b.py", 10), match("src/c.py", 10)]}
        expanded = structured.add_source_context(evidence)
        self.assertEqual([(c["path"], c["anchor_line"]) for c in expanded["context"]],
                         [("src/a.py", 30), ("src/b.py", 10)])  # max 2, overlap skipped
        for item in expanded["context"]:
            self.assertLessEqual(item["end_line"] - item["start_line"] + 1, structured.CONTEXT_LINES)
        # Very long lines: each line is capped, snippets are trimmed around their
        # match, and the whole evidence stays within the result budget.
        self._write("src/wide.py", "\n".join(f"w{n} = '{'x' * 400}'" for n in range(1, 41)))
        wide = {"matches": [match("src/wide.py", 10), match("src/wide.py", 35)]}
        expanded = structured.add_source_context(wide)
        self.assertLessEqual(len(json.dumps(expanded, ensure_ascii=True)),
                             existing_agent.MAX_TOOL_RESULT_CHARS)
        for item in expanded["context"]:
            rows = dict(self._rows(item))
            self.assertIn(item["anchor_line"], rows)
            self.assertGreaterEqual(len(rows), structured.CONTEXT_MIN_LINES)
            self.assertTrue(all(len(text) <= 240 + len(" [LINE TRUNCATED]") for text in rows.values()))
        with patch.object(existing_agent, "MAX_TOOL_RESULT_CHARS", 200):
            self.assertIs(structured.add_source_context(wide), wide)  # nothing fits: none added

    def test_missing_or_malformed_evidence_fails_safe(self):
        malformed = {"matches": [
            {"path": "src/client.py", "line": None, "kind": "filename", "text": ""},
            {"path": "src/client.py", "line": 0, "kind": "content"},
            {"path": "src/client.py", "line": "2", "kind": "content"},
            {"path": "src/client.py", "line": 999, "kind": "content"},  # beyond end of file
            {"path": None, "line": 2, "kind": "content"}, "not a match"]}
        self.assertIs(structured.add_source_context(malformed), malformed)
        empty = {}
        self.assertIs(structured.add_source_context(empty), empty)
        evidence = {"matches": [{"path": "src/client.py", "line": 3, "kind": "content"}],
                    "context": [
                        {"path": "src/client.py", "start_line": "1", "end_line": 2},
                        {"path": "src/client.py", "start_line": 2, "end_line": 1},
                        {"path": "src/client.py", "start_line": 1, "end_line": 400},
                        {"path": 7, "start_line": 1, "end_line": 2}, "junk"]}
        verdict, citations = structured.check_citations("See src/client.py:1.", evidence)
        self.assertEqual((verdict, citations[0]["status"]), ("UNSUPPORTED", "LINE_NOT_IN_EVIDENCE"))
        evidence["context"] = "not a list"
        self.assertEqual(structured.check_citations("src/client.py:3", evidence)[0], "LOCATED")

    def test_keyword_fallback_results_also_get_context(self):
        result, _ = self._fallback("Defined at src/client.py:2; it returns urlopen at src/client.py:3.")
        self.assertEqual(result.evidence["search_mode"], "keyword_fallback")
        self.assertEqual([(c["anchor_line"], c["start_line"], c["end_line"])
                          for c in result.evidence["context"]], [(2, 1, 3)])
        self.assertEqual([c["status"] for c in result.citations],
                         [structured.LOCATED, structured.CONTEXT_LOCATED])
        self.assertEqual(result.status, structured.FALLBACK_LOCATED)

    def test_display_separates_context_from_search_matches(self):
        import io
        from contextlib import redirect_stdout
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            structured.display(self._service_session("src/service.py:4")[0])
        printed = buffer.getvalue()
        self.assertLess(printed.index("ACTUAL APPROVED SEARCH"),
                        printed.index("SURROUNDING SOURCE CONTEXT (not proof)"))
        self.assertIn("around search match line 3", printed)


if __name__ == "__main__":
    unittest.main()


class RecoveryTests(unittest.TestCase):
    """Search Codebase (recover=True): a source-required question is searched even
    when the model declines or its proposal is invalid."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="localcodepilot_recovery_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        files = {
            "web/routes.py": "def handle_chat_route(request):\n    body = request.json()\n"
                             "    return forward(body)\n",
            "llm/transport.py": "from urllib.request import urlopen\n\n\n"
                                "def post_payload(payload):\n    # sends the HTTP request to the model server\n"
                                "    return urlopen(MODEL_URL, data=payload)\n",
            "llm/checks.py": "def reject_empty_input(text):\n    if not text.strip():\n"
                             "        raise ValueError('empty input')\n",
            ".env": "API_KEY=DO_NOT_EXPOSE\n",
            "evals/cases.py": "EXPECTED = 'DO_NOT_EXPOSE'\n",
        }
        for relative, text in files.items():
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        patched = patch.dict(repo.REPOSITORIES, {"localcodepilot": self.root}, clear=True)
        patched.start()
        self.addCleanup(patched.stop)

    QUESTION = ("Which function sends the HTTP request to the model server? "
                "Where does empty input validation happen?")

    def run_recovering(self, question, *replies):
        fake = FakeOllama(*replies)
        with patch.object(existing_agent, "execute_approved_tool",
                          wraps=existing_agent.execute_approved_tool) as dispatch, \
                patch.object(repo, "search_question_parts", wraps=repo.search_question_parts) as keyword:
            result = structured.run_session(question, fake, require_source=True, recover=True)
        return result, fake, dispatch, keyword

    def test_model_refusal_triggers_keyword_search_of_each_question_part(self):
        result, fake, dispatch, keyword = self.run_recovering(
            self.QUESTION, proposal("answer_without_tool", ""),
            "post_payload at llm/transport.py:6 sends it; reject_empty_input at llm/checks.py:2 checks it.")
        self.assertEqual(result.status, structured.RECOVERED_LOCATED)
        self.assertEqual(result.proposal, {"action": "answer_without_tool", "query": ""})  # kept as recorded
        self.assertIn("The model proposed answering without a search.", result.detail)
        self.assertEqual(result.evidence["search_mode"], "recovered_keyword")
        self.assertEqual(len(result.evidence["question_parts"]), 2)  # both parts ranked ...
        self.assertEqual(keyword.call_count, 1)  # ... in one bounded scan
        self.assertEqual(len(keyword.call_args.args[0]), 2)
        dispatch.assert_not_called()  # no identifier in the question: no literal search
        self.assertEqual({c["path"] for c in result.evidence["context"]}, {"llm/transport.py", "llm/checks.py"})
        self.assertEqual(len(fake.payloads), 2)  # the proposal and one answer
        self.assertIn("did not propose a search", fake.payloads[1]["messages"][1]["content"])

    def test_malformed_proposal_is_never_executed_but_the_question_is_searched(self):
        result, fake, dispatch, _ = self.run_recovering(
            "Where is `reject_empty_input` defined?", proposal("run_shell", "rm -rf /"),
            "It is defined at llm/checks.py:1.")
        self.assertIn("proposal was rejected", result.detail)
        # Exactly one dispatcher search, for the name written in the question.
        self.assertEqual([c.args for c in dispatch.call_args_list],
                         [("search_repository_code", {"query": "reject_empty_input", "limit": structured.SEARCH_LIMIT})])
        self.assertEqual(result.evidence["search_mode"], "recovered_literal")
        self.assertEqual(result.status, structured.RECOVERED_LOCATED)

    def test_no_relevant_source_is_reported_honestly_without_an_answer(self):
        result, fake, dispatch, _ = self.run_recovering(
            "How are quantum flux capacitors calibrated?", proposal("answer_without_tool", ""))
        self.assertEqual(result.status, "NO_MATCHES")
        self.assertIn("found no matching source", result.detail)
        self.assertEqual(result.answer, "")
        self.assertEqual(len(fake.payloads), 1)  # no answer was generated
        # One literal search for its most distinctive word was the only dispatcher call.
        self.assertEqual([c.args[1]["query"] for c in dispatch.call_args_list], ["capacitors"])

    def test_valid_proposal_is_unchanged_and_recovery_is_opt_in(self):
        with patch.object(structured, "recover_search") as recover:
            result = structured.run_session(
                "Where is post_payload?", FakeOllama(proposal("search_repository_code", "post_payload"),
                                                     "See llm/transport.py:4."),
                require_source=True, recover=True)
            recover.assert_not_called()
        self.assertEqual(result.status, "ANSWER_WITH_SEARCH_EVIDENCE_NOT_FACT_CHECKED")
        self.assertNotIn("search_mode", result.evidence)  # the model's exact search, as before
        refused = structured.run_session(self.QUESTION, FakeOllama(proposal("answer_without_tool", "")),
                                         require_source=True)  # default: CLI and benchmark unchanged
        self.assertEqual(refused.status, "SOURCE_REQUIRED")

    def test_recovery_keeps_permissions_and_resource_limits(self):
        long_question = " ".join(f"Where is input number {w} validated and sent?" for w in
                                 ("one", "two", "three", "four", "five"))
        result, _, dispatch, keyword = self.run_recovering(
            long_question + " Also check `API_KEY` in .env and evals.", proposal("answer_without_tool", ""),
            "See llm/checks.py:1.")
        self.assertEqual(keyword.call_count, 1)  # one scan, whatever the number of parts
        self.assertLessEqual(len(keyword.call_args.args[0]), structured.RECOVERY_MAX_SEARCHES)
        self.assertLessEqual(dispatch.call_count, 1)
        serialised = json.dumps(result.evidence)
        self.assertNotIn("DO_NOT_EXPOSE", serialised)
        self.assertNotIn(".env", {m["path"] for m in result.evidence["matches"]})
        self.assertFalse(any(m["path"].startswith("evals/") for m in result.evidence["matches"]))
        self.assertLessEqual(len(serialised), existing_agent.MAX_TOOL_RESULT_CHARS)


class RecoveredEvidenceSelectionTests(unittest.TestCase):
    """Recovered searches should surface implementation, not docs, comments or constants."""

    FILES = {
        "api/handlers.py": ('"""HTTP handlers for the browser."""\n\n\n'
                            "async def send_note(request: HTTPRequest) -> Response:\n"
                            "    body = await request.json()\n    return Response(forward(body))\n"),
        "backend/transport.py": ('"""Transport helpers."""\nfrom urllib.request import Request, urlopen\n\n'
                                 'MODEL_URL = "http://127.0.0.1:9000/api/chat"\n\n\n'
                                 "def unrelated_helper():\n    return 1\n\n\n"
                                 "def post_to_model(payload):\n    req = Request(\n        MODEL_URL,\n"
                                 "        data=payload,\n    )\n    with urlopen(req) as reply:\n"
                                 "        return reply.read()\n\n\ndef after():\n    return 2\n"),
        "backend/store.py": ('"""Persistent chat history for the web interface."""\nimport sqlite3\n\n\n'
                             "class NoteStore:\n    def __init__(self, path):\n        self.path = path\n\n"
                             "    def _connect(self):\n        return sqlite3.connect(self.path)\n\n"
                             "    def save_note(self, text):\n        self._connect().execute('INSERT', (text,))\n\n"
                             "    def load_notes(self):\n        return self._connect().execute('SELECT').fetchall()\n"),
        "README.md": "The web interface keeps chat history after a restart and can reload it.\n",
    }

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="localcodepilot_evidence_")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        for relative, text in self.FILES.items():
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            (root / relative).write_text(text, encoding="utf-8")
        patched = patch.dict(repo.REPOSITORIES, {"localcodepilot": root}, clear=True)
        patched.start()
        self.addCleanup(patched.stop)

    def recover(self, question, answer):
        fake = FakeOllama(proposal("answer_without_tool", ""), answer)
        return structured.run_session(question, fake, require_source=True, recover=True), fake

    def test_matched_constant_leads_to_the_function_that_uses_it(self):
        # No line inside post_to_model holds two question terms; the URL constant does.
        result, fake = self.recover("Which function sends the HTTP request to the model chat API?",
                                    "post_to_model at backend/transport.py:11 sends it.")
        first = result.evidence["matches"][0]
        self.assertEqual((first["path"], first["line"], first["match_type"]),
                         ("backend/transport.py", 11, "uses_constant"))
        self.assertEqual((first["constant"], first["first_use"]), ("MODEL_URL", "backend/transport.py:13"))
        snippet = next(c for c in result.evidence["context"] if c["path"] == "backend/transport.py")
        self.assertEqual(snippet["start_line"], 11)  # starts at the def, not in the previous function
        self.assertLess(snippet["end_line"], 20)     # and stops before the next one
        self.assertNotIn("unrelated_helper", snippet["text"])
        self.assertNotIn("def after", snippet["text"])
        self.assertIn("it does not show who calls it, or when",
                      fake.payloads[1]["messages"][1]["content"])  # located, not a relationship
        self.assertEqual(result.status, structured.RECOVERED_LOCATED)

    def test_matched_module_docstring_leads_to_its_definitions_not_prose(self):
        result, _ = self.recover("How does the web interface keep chat history after a restart?",
                                 "NoteStore.load_notes (backend/store.py:15) reads it back.")
        outline = [(m["line"], m["text"]) for m in result.evidence["matches"]
                   if m.get("match_type") == "module_outline"]
        self.assertEqual(outline, [(5, "class NoteStore:"), (12, "def save_note(self, text):"),
                                   (15, "def load_notes(self):")])  # public definitions only
        paths = [m["path"] for m in result.evidence["matches"]]
        if "README.md" in paths:  # prose may remain, but only after the implementation locations
            self.assertGreater(paths.index("README.md"), max(
                i for i, m in enumerate(result.evidence["matches"]) if m.get("match_type") == "module_outline"))
        self.assertEqual([c["anchor_line"] for c in result.evidence["context"]
                          if c["path"] == "backend/store.py"], [5])  # one snippet, for the class
        self.assertEqual({c["citation"]: c["status"] for c in result.citations}["backend/store.py:15"],
                         structured.LOCATED)

    def test_class_methods_that_perform_the_asked_operations_are_shown_in_full(self):
        result, fake = self.recover("How does the web interface keep chat history after a restart? "
                                    "Cite the lines that store and reload it.", "Not verified.")
        ranked = [(m["line"], m["function"], m["end_line"]) for m in result.evidence["matches"] if m.get("ranked")]
        self.assertEqual(ranked, [(12, "NoteStore.save_note", 13), (15, "NoteStore.load_notes", 16)])
        self.assertEqual(sorted(c["anchor_line"] for c in result.evidence["context"]
                                if c["path"] == "backend/store.py"), [12, 15])  # 3 lines apart, both shown
        sent = fake.payloads[1]["messages"][1]["content"]
        self.assertIn("backend/store.py:13|         self._connect().execute('INSERT', (text,))", sent)
        self.assertIn("backend/store.py:16|         return self._connect().execute('SELECT').fetchall()", sent)
        self.assertNotIn("backend/store.py:6|", sent)  # the initializer is not offered as the answer
        self.assertIn("function NoteStore.save_note, chosen by Python", sent)
        self.assertEqual(structured.missing_operations("Where is it stored and reloaded?", result.evidence), [])
        self.assertEqual(result.notes, [])

    def test_ranking_uses_the_method_source_and_stays_within_budgets(self):
        root = repo.REPOSITORIES["localcodepilot"]
        body = "".join(f"        row_{n} = self.db.execute('INSERT INTO t VALUES (?)', ('{'v' * 30}',))\n"
                       for n in range(30))
        (root / "backend" / "records.py").write_text(
            '"""Persistent record keeping for the archive service."""\n\n\nclass Archive:\n'
            + "".join(f"    def helper_{n}(self):\n        return {n}\n\n" for n in range(8))
            + "    def save_everything(self):\n        return None\n\n"  # name only: no operation
            + "    def put_rows(self):\n" + body + "        self.db.commit()\n\n"
            + "    def rows(self):\n        return self.db.execute('SELECT * FROM t').fetchall()\n",
            encoding="utf-8")
        for i in range(10):
            (root / f"backend/weak{i}.py").write_text(f"X{i} = 'archive record {'w' * 220}'\n", encoding="utf-8")
        result, fake = self.recover("How does the archive service keep records? Which lines store and "
                                    "reload the archive records?", "Not verified.")
        ranked = [m["function"] for m in result.evidence["matches"] if m.get("ranked")]
        self.assertEqual(ranked, ["Archive.put_rows", "Archive.rows"])  # not save_everything
        self.assertLessEqual(len(json.dumps(result.evidence, ensure_ascii=True)), existing_agent.MAX_TOOL_RESULT_CHARS)
        put = next(c for c in result.evidence["context"] if c["path"] == "backend/records.py"
                   and c["anchor_line"] == 32)
        self.assertLessEqual(put["end_line"] - put["start_line"] + 1, structured.CONTEXT_LINES)
        self.assertIn("[function continues to line 63;", fake.payloads[1]["messages"][1]["content"])
        bare = [m for m in result.evidence["matches"] if m.get("match_type") == "module_outline" and not m.get("ranked")]
        self.assertEqual(bare, [])  # bare names gave way first under the budget

    def test_documentation_questions_keep_prose_and_parts_share_one_scan(self):
        root = repo.REPOSITORIES["localcodepilot"]
        (root / "backend" / "history.py").write_text("def restore_chat_history():\n    return 1\n", encoding="utf-8")
        docs = repo.search_question_parts(["Which README section says chat history survives a restart?"])
        self.assertEqual(docs["parts"][0]["matches"][0]["path"], "README.md")
        code = repo.search_question_parts(["How does the web interface keep chat history after a restart?"])
        self.assertEqual(code["parts"][0]["matches"][0]["path"], "backend/history.py")  # code before prose
        (root / "backend" / "history.py").unlink()
        with patch.object(repo, "_read_file", wraps=repo._read_file) as reads:
            both = repo.search_question_parts(["Which function sends the HTTP request?",
                                               "Where is chat history stored after a restart?"])
        self.assertEqual(reads.call_count, len(self.FILES))  # each file read once for both parts
        self.assertEqual(len(both["parts"]), 2)

    def test_three_part_question_gets_source_for_each_role_instead_of_weak_lines(self):
        root = repo.REPOSITORIES["localcodepilot"]
        (root / "backend" / "checks.py").write_text(
            "def reject_empty_input(text):\n    if not text.strip():\n        raise ValueError('empty')\n"
            + "".join(f"    if len(text) > {n}000:\n        raise ValueError('too long for limit {n}: {'detail ' * 18}')\n"
                      for n in range(1, 6)) + "    return text\n", encoding="utf-8")
        for i in range(6):  # long, weak single-line candidates (two generic words each)
            (root / f"backend/notes{i}.py").write_text(f"NOTE_{i} = 'model chat {'x' * 200}'\n", encoding="utf-8")
        result, fake = self.recover(
            "Which function sends the HTTP request to the model chat API? Which browser handler receives "
            "the note request? Where does empty input validation happen?", "Not verified.")
        self.assertEqual({c["path"] for c in result.evidence["context"]},
                         {"backend/transport.py", "api/handlers.py", "backend/checks.py"})
        self.assertLessEqual(len(json.dumps(result.evidence, ensure_ascii=True)), existing_agent.MAX_TOOL_RESULT_CHARS)
        sent = fake.payloads[1]["messages"][1]["content"]
        self.assertIn("backend/checks.py:2|     if not text.strip():", sent)
        self.assertIn("backend/checks.py:14|     return text", sent)  # the whole function, not a cut-off part

    def test_weak_single_lines_give_way_to_a_whole_third_function(self):
        root = repo.REPOSITORIES["localcodepilot"]
        for name in ("a", "b", "c"):
            (root / f"roles/{name}.py").parent.mkdir(parents=True, exist_ok=True)
            (root / f"roles/{name}.py").write_text(
                f"def role_{name}(value):\n" + "".join(f"    value = step_{name}_{n}(value, '{'p' * 42}')\n"
                                                     for n in range(12)) + "    return value\n", encoding="utf-8")
        weak = [{"path": f"weak/{i}.py", "line": 1, "kind": "content", "text": "w" * 200} for i in range(4)]
        evidence = {"matches": [{"path": f"roles/{n}.py", "line": 1, "kind": "content", "text": f"def role_{n}(value):"}
                                for n in ("a", "b", "c")] + weak}
        third = lambda keep: next(  # noqa: E731
            (c for c in structured.add_source_context(evidence, distinct_files=True, def_blocks=True, max_snippets=3,
                                                      keep_matches=keep)["context"] if c["path"] == "roles/c.py"), None)
        old, new = third(structured.CONTEXT_KEEP_MATCHES), third(structured.RECOVERY_KEEP_MATCHES)
        self.assertTrue(old is None or old["end_line"] < 14)  # four kept lines: c cut short or missing
        self.assertEqual((new["start_line"], new["end_line"]), (1, 14))  # weak lines dropped: whole function
        with patch.object(structured, "add_source_context", wraps=structured.add_source_context) as context:
            self.recover("Which function sends the HTTP request to the model chat API? Where does empty "
                         "input validation happen?", "Not verified.")
        self.assertEqual(context.call_args.kwargs["keep_matches"], structured.RECOVERY_KEEP_MATCHES)

    def test_pointer_resolution_and_evidence_budget_are_bounded(self):
        loaded = []
        real = structured._analyser

        def counting():
            analyser = real()
            original = analyser.load
            analyser.load = lambda path: loaded.append(path) or original(path)
            return analyser
        with patch.object(structured, "_analyser", counting):
            result, _ = self.recover(
                "Which function sends the HTTP request to the model chat API? How does the web interface "
                "keep chat history after a restart? Which browser handler sends notes?", "See backend/store.py:5.")
        self.assertLessEqual(len(set(loaded)), structured.RECOVERY_MAX_POINTER_FILES)
        self.assertLessEqual(len(json.dumps(result.evidence, ensure_ascii=True)),
                             existing_agent.MAX_TOOL_RESULT_CHARS)
        # The omitted-for-context marker is counted inside the budget (regression).
        wide = {"matches": [{"path": "backend/transport.py", "line": 11, "kind": "content",
                             "text": "def post_to_model(payload):"}]
                + [{"path": f"x{i}.py", "line": 1, "kind": "content", "text": "w" * 235} for i in range(14)]}
        expanded = structured.add_source_context(wide, def_blocks=True)
        self.assertGreater(expanded["matches_omitted_for_context"], 0)
        self.assertLessEqual(len(json.dumps(expanded, ensure_ascii=True)), existing_agent.MAX_TOOL_RESULT_CHARS)


class GroundedAnswerTests(unittest.TestCase):
    """What the answer model reads, and deterministic checks of what it writes."""

    EVIDENCE = {
        "note": "Keyword candidates.", "bytes_read": 123456, "terms": ["send"],
        "matches": [
            {"path": "llm/transport.py", "line": 4, "kind": "content", "text": "def post_payload(payload):",
             "matched_terms": ["post"]},
            {"path": "llm/checks.py", "line": 1, "kind": "content", "text": "def reject_empty_input(text):"},
        ],
        "context": [{"kind": "surrounding_context", "path": "llm/transport.py", "anchor_line": 4,
                     "start_line": 4, "end_line": 9,
                     "text": "4| def post_payload(payload):\n5|     return urlopen(MODEL_URL, data=payload)\n"
                             "6| \n7| \n8| def later():"}],
    }

    def test_every_shown_line_carries_its_label_and_unread_bodies_are_marked(self):
        text = structured.render_evidence(self.EVIDENCE)
        self.assertIn("llm/transport.py:5|     return urlopen(MODEL_URL, data=payload)", text)
        self.assertIn("llm/checks.py:1| def reject_empty_input(text):   [definition line only; body NOT shown]", text)
        self.assertIn("llm/transport.py:8| def later():   [definition line only; body NOT shown]", text)
        self.assertEqual(text.count("def post_payload"), 1)  # a line inside a snippet is not repeated
        for metadata in ("bytes_read", "123456", "matched_terms", "{"):
            self.assertNotIn(metadata, text)
        payload = structured.answer_payload("Which function posts?", self.EVIDENCE)
        self.assertIn("copying the label", payload["messages"][0]["content"])
        self.assertIn("Not verified:", payload["messages"][0]["content"])
        self.assertTrue(payload["messages"][1]["content"].endswith(text))
        # The citation checks are unchanged: they read the same matches and context.
        _, cited = structured.check_citations("See llm/transport.py:5.", self.EVIDENCE)
        self.assertEqual(cited[0]["status"], structured.CONTEXT_LOCATED)

    def test_invented_names_and_unread_bodies_are_flagged_unless_uncertainty_is_stated(self):
        bad = structured.answer_notes(
            "post_payload (llm/transport.py:4) sends it via `HTTPClient`. reject_empty_input strips "
            "whitespace and raises an error.", self.EVIDENCE)
        joined = " ".join(bad)
        self.assertIn("HTTPClient, which does not appear in the evidence", joined)
        self.assertIn("mentions reject_empty_input, but only its definition line was shown", joined)
        honest = structured.answer_notes(
            "post_payload (llm/transport.py:4) calls urlopen (llm/transport.py:5). "
            "Not verified: what reject_empty_input (llm/checks.py:1) does; its body was not shown.",
            self.EVIDENCE)
        self.assertEqual(honest, [])
        # A plain English word that happens to be a function name is not a reference to it.
        evidence = {"matches": [{"path": "s.py", "line": 9, "kind": "content", "text": "def create(self):"}]}
        self.assertEqual(structured.answer_notes("It runs a script to create the tables (s.py:9).", evidence), [])
        self.assertEqual(len(structured.answer_notes("`create` adds a row (s.py:9).", evidence)), 1)
        self.assertEqual(len(structured.answer_notes("store.create() adds a row (s.py:9).", evidence)), 1)

    def test_setup_code_is_not_accepted_as_the_operation_the_question_asks_about(self):
        question = "How is chat history kept after a restart? Cite the lines that store and reload it."
        setup = {"context": [{"path": "s.py", "anchor_line": 1, "start_line": 1, "end_line": 5, "text": (
            "1| class Store:\n2|     def __init__(self, path):\n3|         # rows are inserted and read later\n"
            "4|         self.db = sqlite3.connect(path)\n5|         self.db.executescript(SCHEMA)")}],
            "matches": [{"path": "s.py", "line": 9, "kind": "content", "text": "def save_row(self, row):"},
                        {"path": "README.md", "line": 2, "kind": "content", "text": "Rows are saved and loaded."}]}
        self.assertEqual(structured.missing_operations(question, setup), ["save", "load"])
        notes = structured.answer_notes("Lines s.py:4-5 store and reload the history.", setup, question)
        self.assertTrue(any("saves or writes or reads or loads data, but no retrieved source line does that"
                            in n for n in notes))
        shown = {**setup, "matches": [{"path": "s.py", "line": 12, "kind": "content",
                                       "text": "self.db.execute('INSERT INTO rows VALUES (?)', (row,))"}]}
        self.assertEqual(structured.missing_operations(question, shown), ["load"])
        self.assertEqual(structured.missing_operations("Which class opens the database?", setup), [])
