"""AI Agent bridge (server/agent_bridge.py) through the real API, with tests/fake_supervisor.py as the supervisor.

Real child processes and real pipes; no model, no MCP server, no sandbox, no network. Covers the guards
(origin, custom header, session cookie, one-time token), duplicate / replayed / expired / wrong-code decisions,
cancellation, malformed and forged events, the single-run and model-competition limits, restarts and process
cleanup. The real supervisor's side of the protocol is tested in the harness (tests/test_supervisor_6b.py).
"""

import json
import os
import sys
import tempfile
import time
import unittest
import unittest.mock
from pathlib import Path

try:
    from starlette.testclient import TestClient
    from server import agent_bridge as ab
    from server import api, storage
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("starlette is not installed; run with .venv/bin/python")

from tests.test_web_api import FakeModels, ScriptedModel

FAKE = str(Path(__file__).resolve().parent / "fake_supervisor.py")
ORIGIN = "http://127.0.0.1:8765"
H = {"origin": ORIGIN, "x-lcp-agent": "1", "sec-fetch-site": "same-origin"}
OK_RESOURCES = lambda: {"ok": True, "detail": "fine"}  # noqa: E731


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return pid in {p for p, *_ in ab.process_table()}


def launcher_for(scenario: str):
    def launch(request, control_fd, events_fd):
        return [sys.executable, "-I", FAKE, scenario, ab.WORKSPACE_LABEL, "--control-fd", str(control_fd), "--events-fd",
                str(events_fd), "--", request]
    return launch


class AgentBase(unittest.TestCase):
    scenario = "direct"
    approval_timeout = 60

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="lcp_agent_")
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.db = self.tmp / "data" / "chats.sqlite3"
        self.model = ScriptedModel()
        self.client = self.make_client(self.scenario)

    def make_client(self, scenario, **options):
        opts = {"launcher": launcher_for(scenario), "resource_check": OK_RESOURCES, "check_harness": False,
                "approval_timeout_s": self.approval_timeout, "status_command": [sys.executable, "-c",
                "import json; print(json.dumps({'mcp': {'tools': ['inspect_csv', 'inspect_python']}}))"]}
        opts.update(options)
        self.app = api.create_app(storage.ChatStore(self.db), FakeModels(), self.model, static_dir=None,
                                  agent_options=opts)
        self.bridge = self.app.state.agent
        self.addCleanup(self.bridge.shutdown)
        return TestClient(self.app, base_url=ORIGIN)

    def chat(self, client=None):
        return (client or self.client).post("/api/conversations", json={}).json()["id"]

    def start(self, content="How many rows are in sales.csv?", cid=None, client=None, headers=H):
        client = client or self.client
        return client.post("/api/agent/runs", json={"conversation_id": cid or self.chat(client), "content": content},
                           headers=headers)

    def poll(self, rid, until, client=None, seconds=20):
        client = client or self.client
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            view = client.get(f"/api/agent/runs/{rid}").json()
            if view.get("state") in until:
                return view
            time.sleep(0.05)
        raise AssertionError(f"run never reached {until}: {view}")

    def decide(self, rid, token, decision="approve", card=None, client=None, headers=H, **over):
        body = {"decision": decision, "token": token, "digest": card["digest"] if card else None,
                "approval_code": card["approval_code"] if card else None, **over}
        return (client or self.client).post(f"/api/agent/runs/{rid}/decision", json=body, headers=headers)

    def stored(self, cid):
        return self.client.get(f"/api/conversations/{cid}").json()["messages"]


class Guards(AgentBase):
    def test_state_changing_routes_require_origin_header_and_custom_header(self):
        cid = self.chat()
        body = {"conversation_id": cid, "content": "hi"}
        for headers in ({}, {"x-lcp-agent": "1"}, {"origin": ORIGIN}, {**H, "origin": "http://evil.example"},
                        {**H, "sec-fetch-site": "cross-site"}, {**H, "sec-fetch-site": "same-site"},
                        {**H, "x-lcp-agent": "0"}):
            with self.subTest(headers=headers):
                self.assertEqual(self.client.post("/api/agent/runs", json=body, headers=headers).status_code, 403)
        self.assertEqual(self.client.post("/api/agent/runs", content=b"{}", headers={**H, "content-type":
                                                                                  "text/plain"}).status_code, 415)
        self.assertEqual(self.client.post("/api/agent/runs/" + "a" * 32 + "/cancel", json={}).status_code, 403)
        self.assertEqual(self.client.post("/api/agent/runs/" + "a" * 32 + "/decision", json={}).status_code, 403)
        self.assertEqual(self.stored(cid), [])                              # nothing stored, nothing launched
        self.assertIsNone(self.client.app.state.turns.agent_active)

    def test_session_cookie_is_httponly_strict_and_scoped(self):
        response = self.start()
        self.assertEqual(response.status_code, 201)
        cookie = response.headers["set-cookie"].lower()
        for part in ("lcp_agent_session=", "httponly", "samesite=strict", "path=/api/agent"):
            self.assertIn(part, cookie)
        self.poll(response.json()["run"]["run_id"], ("done",))

    def test_agent_function_is_refused_on_the_ordinary_message_route(self):
        cid = self.chat()
        r = self.client.post(f"/api/conversations/{cid}/messages", json={"content": "x", "function": "agent"})
        self.assertEqual(r.status_code, 422)

    def test_bad_input_is_refused_before_anything_starts(self):
        cid = self.chat()
        for content in ("", "   ", "x" * (ab.MAX_REQUEST_CHARS + 1), "a\x00b", 5, None):
            with self.subTest(content=str(content)[:10]):
                self.assertEqual(self.start(content, cid).status_code, 422)
        self.assertEqual(self.start("x", "f" * 32).status_code, 404)
        self.assertEqual(self.client.post("/api/agent/runs", json={"conversation_id": "../x", "content": "x"},
                                          headers=H).status_code, 404)
        self.assertEqual(self.stored(cid), [])

    def test_launch_command_is_fixed_and_the_request_comes_after_the_separator(self):
        cmd = ab.supervisor_command("--approval tty; rm -rf ~", 7, 9)
        self.assertEqual(cmd[:3], [str(ab.LAB_PYTHON), "-I", str(ab.SUPERVISOR)])
        self.assertEqual(cmd[-2:], ["--", "--approval tty; rm -rf ~"])
        self.assertEqual(cmd[3:-2], ["--approval", "pipe", "--control-fd", "7", "--events-fd", "9", "--timeout",
                                     str(ab.RUN_TIMEOUT_S), "--answer-mode", "evidence"])
        self.assertEqual(set(ab.ENV), {"PATH", "HOME", "LANG"})

    def test_resources_too_low_refuse_before_launching(self):
        client = self.make_client("direct", resource_check=lambda: {"ok": False, "detail": "Only 7.0 GiB free"})
        cid = self.chat(client)
        r = self.start(cid=cid, client=client)
        self.assertEqual((r.status_code, r.json()["error"]), (503, "Only 7.0 GiB free"))
        self.assertEqual(client.get(f"/api/conversations/{cid}").json()["messages"], [])

    def test_status_reports_capabilities_without_secrets(self):
        data = self.client.get("/api/agent/status").json()
        self.assertEqual(data["workspace"], ab.WORKSPACE_LABEL)
        self.assertEqual(data["harness"]["mcp"]["tools"], ["inspect_csv", "inspect_python"])
        self.assertTrue(any("web_search" in u for u in data["unavailable"]))
        self.assertIsNone(data["active_run"])
        self.assertNotIn("token", json.dumps(data))


class ApprovalFlow(AgentBase):
    scenario = "card:inspect_csv"

    def awaiting(self, content="How many rows are in sales.csv?"):
        r = self.start(content)
        self.assertEqual(r.status_code, 201, r.text)
        rid, token = r.json()["run"]["run_id"], r.json()["token"]
        view = self.poll(rid, ("awaiting_approval",))
        return rid, token, view, r.json()["run"]["conversation_id"]

    def test_exact_card_is_shown_then_one_approval_runs_once(self):
        rid, token, view, cid = self.awaiting()
        card = view["card"]
        self.assertEqual((card["tool"], card["arguments"], card["workspace"]),
                         ("inspect_csv", {"path": "sales.csv"}, ab.WORKSPACE_LABEL))
        self.assertNotIn("token", json.dumps(view))
        # wrong code / wrong token / stale digest / missing token: refused and NOT consumed
        self.assertEqual(self.decide(rid, token, card=card, approval_code="AAAAAAAA").status_code, 422)
        self.assertEqual(self.decide(rid, token.upper(), card=card).status_code, 403)
        self.assertEqual(self.decide(rid, None, card=card).status_code, 403)
        self.assertEqual(self.decide(rid, token, card=card, digest="0" * 64).status_code, 409)
        self.assertEqual(self.decide(rid, token, decision="maybe", card=card).status_code, 422)
        ok = self.decide(rid, token, card=card)
        self.assertEqual((ok.status_code, ok.json()["decision"]), (200, "approve"))
        for again in ("approve", "deny"):                                  # duplicate / replay / change of mind
            self.assertEqual(self.decide(rid, token, decision=again, card=card).status_code, 409)
        done = self.poll(rid, ("done",))
        assistant = self.stored(cid)[-1]
        trace = assistant["report"]["agent_run"]
        self.assertEqual(trace["kind"], "mcp")
        self.assertEqual(trace["verified"]["approval"]["decision"], "approve")
        self.assertEqual(trace["verified"]["card"]["approval_code"], card["approval_code"])
        self.assertEqual(trace["reported"]["mcp_executions"], 1)
        self.assertEqual((done["decided_via"], assistant["function"]), ("user", "agent"))
        self.assertNotIn(token, self.db.read_bytes().decode("utf-8", "replace"))   # never stored
        self.assertNotIn(token, json.dumps(self.stored(cid)))

    def test_deny_runs_nothing_and_is_labelled(self):
        rid, token, view, cid = self.awaiting()
        self.assertEqual(self.decide(rid, token, decision="deny", card=view["card"]).status_code, 200)
        self.poll(rid, ("done",))
        trace = self.stored(cid)[-1]["report"]["agent_run"]
        self.assertEqual((trace["kind"], trace["verified"]["approval"]["decision"]), ("denied", "deny"))
        self.assertEqual((trace["reported"]["mcp_executions"], trace["reported"]["search_handoffs"]), (0, 0))

    def test_another_browser_session_cannot_see_or_decide(self):
        rid, token, view, _ = self.awaiting()
        other = TestClient(self.app, base_url=ORIGIN)                       # no session cookie
        self.assertEqual(other.get(f"/api/agent/runs/{rid}").status_code, 404)
        self.assertEqual(self.decide(rid, token, card=view["card"], client=other).status_code, 404)
        other.cookies.set(ab.COOKIE, "x" * 43, path="/api/agent")            # a guessed session
        self.assertEqual(self.decide(rid, token, card=view["card"], client=other).status_code, 404)
        self.assertEqual(other.post(f"/api/agent/runs/{rid}/cancel", json={}, headers=H).status_code, 404)
        self.assertEqual(self.client.post(f"/api/agent/runs/{rid}/cancel", json={}, headers=H).status_code, 200)

    def test_a_token_from_an_earlier_run_is_useless(self):
        rid1, token1, view1, _ = self.awaiting()
        self.decide(rid1, token1, decision="deny", card=view1["card"])
        self.poll(rid1, ("done",))
        rid2, token2, view2, _ = self.awaiting()
        self.assertEqual(self.decide(rid2, token1, card=view2["card"]).status_code, 403)     # replayed token
        self.assertEqual(self.decide(rid2, token2, card=view1["card"]).status_code, 409)     # replayed card
        self.assertEqual(self.decide(rid1, token1, card=view1["card"]).status_code, 409)     # finished run
        self.assertEqual(self.decide(rid2, token2, card=view2["card"]).status_code, 200)

    def test_refresh_while_waiting_shows_the_same_card(self):
        rid, token, view, _ = self.awaiting()
        status = self.client.get("/api/agent/status").json()
        self.assertEqual(status["active_run"]["run_id"], rid)
        self.assertEqual(status["active_run"]["card"], view["card"])
        self.assertEqual(self.decide(rid, token, card=view["card"]).status_code, 200)
        self.poll(rid, ("done",))

    def test_cancel_while_waiting_denies_and_stores_a_cancellation(self):
        rid, token, view, cid = self.awaiting()
        r = self.client.post(f"/api/agent/runs/{rid}/cancel", json={}, headers=H)
        self.assertEqual(r.status_code, 200)
        done = self.poll(rid, ("cancelled",))
        self.assertEqual((done["decision"], done["decided_via"]), ("deny", "cancelled"))
        self.assertEqual(self.decide(rid, token, card=view["card"]).status_code, 409)
        last = self.stored(cid)[-1]
        self.assertTrue(last["content"].startswith("Cancelled."))
        self.assertEqual(last["report"]["agent_run"]["kind"], "cancelled")
        self.assertEqual(self.client.post(f"/api/agent/runs/{rid}/cancel", json={}, headers=H).status_code, 409)

    def test_only_one_run_and_no_competing_model_turns(self):
        rid, token, view, cid = self.awaiting()
        self.assertEqual(self.start("again").status_code, 409)                         # second agent run
        other = self.chat()
        busy = self.client.post(f"/api/conversations/{other}/messages", json={"content": "hi", "function": "general"})
        self.assertEqual((busy.status_code, busy.json()["error"]), (409, api.AGENT_BUSY))
        self.assertEqual(self.client.post(f"/api/conversations/{cid}/messages",
                                          json={"content": "Where is ChatStore?", "function": "search"}).status_code,
                         409)                                                          # same chat is busy
        self.decide(rid, token, decision="deny", card=view["card"])
        self.poll(rid, ("done",))
        self.model.replies.append("hello")
        self.assertEqual(self.client.post(f"/api/conversations/{other}/messages",
                                          json={"content": "hi", "function": "general"}).status_code, 200)

    def test_a_model_turn_in_progress_blocks_a_new_agent_run(self):
        self.app.state.turns.model_turns = 1
        self.assertEqual(self.start().status_code, 409)
        self.app.state.turns.model_turns = 0


class Expiry(AgentBase):
    scenario = "card:inspect_python"
    approval_timeout = 1

    def test_an_undecided_card_expires_as_a_denial(self):
        r = self.start("What functions are in demo.py?")
        rid, token = r.json()["run"]["run_id"], r.json()["token"]
        view = self.poll(rid, ("awaiting_approval",))
        done = self.poll(rid, ("done",), seconds=15)
        self.assertEqual((done["decision"], done["decided_via"]), ("deny", "expired"))
        self.assertEqual(self.decide(rid, token, card=view["card"]).status_code, 409)


class Hostile(AgentBase):
    def test_valid_digest_for_different_workspace_is_denied(self):
        client = self.make_client("wrong_workspace")
        rid = self.start(client=client).json()["run"]["run_id"]
        view = self.poll(rid, ("failed",), client=client)
        self.assertIsNone(view["card"])
        self.assertEqual(view["decision"], "deny")
        self.assertIn("different workspace", " ".join(self.bridge.runs[rid].problems))


    def test_protocol_violations_stop_the_run_without_running_anything(self):
        for scenario in ("malformed", "bad_seq", "oversize", "unknown_type", "forged_card", "forged_approval",
                         "early_search", "crash"):
            with self.subTest(scenario=scenario):
                client = self.make_client(scenario)
                cid = self.chat(client)
                r = self.start("What functions are in demo.py?", cid=cid, client=client)
                done = self.poll(r.json()["run"]["run_id"], ("failed",), client=client)
                self.assertIsNone(done["card"])
                last = client.get(f"/api/conversations/{cid}").json()["messages"][-1]
                self.assertEqual((last["status"], last["error"]), ("AGENT_FAILED", True))
                self.assertIn("No tool was run", last["content"])
                self.assertIsNone(client.app.state.turns.agent_active)

    def test_hostile_text_is_stored_verbatim_as_data(self):
        client = self.make_client("hostile")
        cid = self.chat(client)
        r = self.start("<script>alert(1)</script>", cid=cid, client=client)
        self.poll(r.json()["run"]["run_id"], ("done",), client=client)
        messages = client.get(f"/api/conversations/{cid}").json()["messages"]
        self.assertEqual(messages[0]["content"], "<script>alert(1)</script>")
        self.assertIn('<img src=x onerror="alert(1)">', messages[1]["content"])  # rendered as text by the UI


class Lifecycle(AgentBase):
    def test_cancel_kills_a_supervisor_that_ignores_sigterm_and_its_other_session_grandchild(self):
        pids_file = self.tmp / "pids.json"
        client = self.make_client(f"hang_tree:{pids_file}")
        r = self.start(client=client)
        rid = r.json()["run"]["run_id"]
        deadline = time.monotonic() + 10
        while not pids_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        pids = json.loads(pids_file.read_text())
        time.sleep(0.8)                                                      # monitor records the tree
        self.assertEqual(client.post(f"/api/agent/runs/{rid}/cancel", json={}, headers=H).status_code, 200)
        self.poll(rid, ("cancelled",), client=client, seconds=20)
        deadline = time.monotonic() + 5
        while any(alive(p) for p in pids) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertEqual([p for p in pids if alive(p)], [])

    def test_shutdown_denies_pending_approvals_and_stops_runs(self):
        client = self.make_client("slow_card")
        r = self.start(client=client)
        rid = r.json()["run"]["run_id"]
        self.poll(rid, ("awaiting_approval",), client=client)
        cid = r.json()["run"]["conversation_id"]
        started = time.monotonic()
        self.bridge.shutdown()
        self.assertLess(time.monotonic() - started, 30)
        run = self.bridge.runs[rid]
        self.assertEqual((run.state, run.decision, run.decided_via), ("cancelled", "deny", "cancelled"))
        self.assertFalse(alive(run.proc.pid))
        self.assertEqual(client.get(f"/api/conversations/{cid}").json()["messages"][-1]["status"], "AGENT_CANCELLED")
        self.assertEqual(self.start(client=client).status_code, 503)        # no new runs while shutting down

    def test_after_a_restart_old_runs_and_tokens_are_gone(self):
        client = self.make_client("card:inspect_csv")
        r = self.start(client=client)
        rid, token = r.json()["run"]["run_id"], r.json()["token"]
        view = self.poll(rid, ("awaiting_approval",), client=client)
        self.bridge.shutdown()                                               # the old server stops
        restarted = self.make_client("card:inspect_csv")                    # same database, new process state
        restarted.cookies = client.cookies
        self.assertEqual(restarted.get(f"/api/agent/runs/{rid}").status_code, 404)
        self.assertEqual(self.decide(rid, token, card=view["card"], client=restarted).status_code, 404)
        self.assertIsNone(restarted.get("/api/agent/status").json()["active_run"])

    def test_harness_must_exist_and_not_be_writable_by_others(self):
        lab = self.tmp / "lab"
        (lab / ".venv" / "bin").mkdir(parents=True)
        (lab / "supervisor_5b.py").write_text("")
        (lab / ".venv" / "bin" / "python").write_text("")
        names = {"LAB": lab, "SUPERVISOR": lab / "supervisor_5b.py", "LAB_PYTHON": lab / ".venv" / "bin" / "python"}
        old = {k: getattr(ab, k) for k in names}
        try:
            for k, v in names.items():
                setattr(ab, k, v)
            os.chmod(lab, 0o755)
            self.assertIsNone(ab.harness_problem())
            os.chmod(lab / "supervisor_5b.py", 0o646)                               # world-writable
            self.assertIn("writable by other users", ab.harness_problem())
            os.chmod(lab / "supervisor_5b.py", 0o664)                               # group staff: other users
            self.assertIn("writable by other users", ab.harness_problem())
            try:                                       # Phase 6C.1: the harness's OWN files may not be group-
                os.chown(lab / "supervisor_5b.py", -1, ab.ADMIN_GID)  # writable, even by group admin
                self.assertIn("writable by other users", ab.harness_problem())
            except PermissionError:
                pass
            os.chmod(lab / "supervisor_5b.py", 0o644)
            self.assertIsNone(ab.harness_problem())
            os.chmod(lab / ".venv", 0o775)                                          # a writable parent directory
            self.assertIn(str(lab / ".venv"), ab.harness_problem())
            os.chmod(lab / ".venv", 0o755)
            ab.SUPERVISOR = lab / "missing.py"
            self.assertIn("not installed", ab.harness_problem())
        finally:
            for k, v in old.items():
                setattr(ab, k, v)


class HarnessPermissions(unittest.TestCase):
    """Phase 6C.1: the narrowed exception for the root-owned, group-admin python.org interpreter."""

    @staticmethod
    def st(uid, gid, mode):
        return os.stat_result((mode, 0, 0, 1, uid, gid, 0, 0, 0, 0))

    def test_rules(self):
        me = os.getuid()
        w = ab._writable_by_others
        with unittest.mock.patch.object(ab, "group_is_root_or_you", return_value=True):
            self.assertFalse(w(self.st(0, 80, 0o100775), False))     # root:admin 775 interpreter (as installed)
            self.assertFalse(w(self.st(0, 0, 0o40775), True))        # root:wheel 775 directory (Versions)
            self.assertTrue(w(self.st(me, 80, 0o100664), False))     # your own file, group admin: refused
            self.assertTrue(w(self.st(0, 20, 0o100775), False))      # root-owned, group staff: refused
            self.assertTrue(w(self.st(0, 80, 0o100777), False))      # world-writable: refused
            self.assertTrue(w(self.st(501 if me != 501 else 502, 20, 0o100644), False))  # another owner
            self.assertFalse(w(self.st(0, 0, 0o41777), True))        # sticky /tmp-style directory
            self.assertTrue(w(self.st(0, 0, 0o40777), True))         # world-writable directory without sticky
        with unittest.mock.patch.object(ab, "group_is_root_or_you", return_value=False):
            self.assertTrue(w(self.st(0, 80, 0o100775), False))      # another admin account exists: refused

    def test_group_membership(self):
        me = ab.pwd.getpwuid(os.getuid()).pw_name
        group = lambda members: unittest.mock.Mock(gr_mem=members)  # noqa: E731
        users = [unittest.mock.Mock(pw_name="root", pw_gid=0), unittest.mock.Mock(pw_name="_www", pw_gid=70)]
        with unittest.mock.patch.object(ab.grp, "getgrgid", return_value=group(["root", me])), \
                unittest.mock.patch.object(ab.pwd, "getpwall", return_value=users):
            self.assertTrue(ab.group_is_root_or_you(80))
        with unittest.mock.patch.object(ab.grp, "getgrgid", return_value=group(["root", me, "mallory"])), \
                unittest.mock.patch.object(ab.pwd, "getpwall", return_value=users):
            self.assertFalse(ab.group_is_root_or_you(80))
        with unittest.mock.patch.object(ab.grp, "getgrgid", return_value=group(["root"])), \
                unittest.mock.patch.object(ab.pwd, "getpwall",
                                           return_value=users + [unittest.mock.Mock(pw_name="eve", pw_gid=80)]):
            self.assertFalse(ab.group_is_root_or_you(80))             # a member by primary group counts too
        with unittest.mock.patch.object(ab.grp, "getgrgid", side_effect=KeyError):
            self.assertFalse(ab.group_is_root_or_you(12345))


class CardChecks(unittest.TestCase):
    def card(self, **over):
        card = {"type": "tool_approval_request", "tool": "inspect_csv", "arguments": {"path": "sales.csv"},
                "workspace": ab.WORKSPACE_LABEL, "user_reference": "sales.csv", "request": "R", "proposal_id": "p",
                "thread_id": "t"}
        card.update(over)
        card["digest"] = ab.proposal_digest(card["thread_id"], card)
        card["approval_code"] = card["digest"][:8].upper()
        return card

    def test_independent_card_checks(self):
        self.assertIsNone(ab.card_problem(self.card(), "R"))
        self.assertIn("different request", ab.card_problem(self.card(), "other"))
        self.assertIn("workspace", ab.card_problem(self.card(workspace="/"), "R"))
        self.assertIn("unknown tool", ab.card_problem(self.card(tool="run_shell"), "R"))
        tampered = self.card()
        tampered["arguments"] = {"path": "../x.csv"}
        self.assertIn("digest does not match", ab.card_problem(tampered, "R"))
        wrong_code = self.card()
        wrong_code["approval_code"] = "AAAAAAAA"
        self.assertIn("approval code", ab.card_problem(wrong_code, "R"))
        extra = self.card()
        extra["auto_approve"] = True
        self.assertIn("fields", ab.card_problem(extra, "R"))
        self.assertIn("search", ab.card_problem(self.card(tool="wiki_search", arguments={"query": "x"},
                                                          search_spec={"hostname": "evil.example", "retries": 0}),
                                                "R"))

    def test_answer_kinds(self):
        def kind(events, tool=None, state="done"):
            return ab.answer_kind({}, {"events": events, "proposal": {"tool": tool} if tool else None}, state)
        self.assertEqual(kind(["replied"]), "direct")
        self.assertEqual(kind(["clarified"]), "clarification")
        self.assertEqual(kind(["approval_denied", "denied"], "inspect_csv"), "denied")
        self.assertEqual(kind(["answered:evidence"], "wiki_search"), "wikipedia")
        self.assertEqual(kind(["answered:model"], "inspect_csv"), "mcp")
        self.assertEqual(kind(["decide_failed:ResourceLimitReached", "guard:low_disk:free_gib=7.00<min_gib=8.00",
                               "failed_closed"]), "resource_stop")
        self.assertEqual(kind(["replied"], state="cancelled"), "cancelled")
        self.assertEqual(ab.answer_kind({}, None, "done"), "failed")
        ask = {"events": ["decided", "replied"], "decision": {"action": "ask", "path": "", "query": "", "message": "?"}}
        self.assertEqual(ab.answer_kind({}, ask, "done"), "clarification")  # Phase 6C.1: "ask" is not a direct answer


class Notices(unittest.TestCase):
    """Phase 6D: why nothing ran is worded by the harness (clarification.py); the bridge only labels who wrote
    the final text and adds the limits sentence under Qwen's own replies."""

    @staticmethod
    def reported(events, action="answer"):
        return {"events": events, "decision": {"action": action, "path": "", "query": "", "message": "m"},
                "validation": {"outcome": "approved_for_review", "action": action, "structural_reasons": [],
                               "intent_concerns": []}}

    def test_text_rule_comes_from_the_harness_events(self):
        self.assertEqual(ab.fixed_text_rule(self.reported(["clarified", "clarification:unsupported_extension"])),
                         "unsupported_extension")
        self.assertEqual(ab.fixed_text_rule(self.reported(["replied", "ask_refined:outside_workspace"], "ask")),
                         "outside_workspace")
        self.assertIsNone(ab.fixed_text_rule(self.reported(["replied"])))
        self.assertIsNone(ab.fixed_text_rule({"events": "junk"}))
        self.assertIsNone(ab.fixed_text_rule(None))

    def test_limits_sentence_only_under_qwens_own_replies(self):
        for request in ("Look up the current weather in Singapore on Google.", "search the web for cats",
                        "what is the bitcoin price right now", "Latest news please"):
            with self.subTest(request=request):
                self.assertEqual(ab.notices("direct", request, self.reported(["replied"])), [ab.LIMITS_TEXT])
        fixed = self.reported(["clarified", "clarification:other_provider_requested"], "wiki_search")
        self.assertEqual(ab.notices("clarification", "search google for cats", fixed), [])  # said by the harness
        self.assertEqual(ab.notices("direct", "What does CSV stand for?", self.reported(["replied"])), [])
        self.assertEqual(ab.notices("denied", "news.csv rows today?", self.reported(["denied"])), [])
        self.assertEqual(ab.notices("mcp", "weather.csv rows", None), [])

    def test_no_reason_sentences_remain_in_the_bridge(self):
        # The 6C.1 table described query_with_non_search_action as "a proposed search query" (wrong); it is gone.
        self.assertFalse(hasattr(ab, "_REASON_TEXT"))
        rejected = {"events": ["clarified", "clarification:generic"], "validation": {
            "outcome": "rejected", "structural_reasons": ["query_with_non_search_action"], "intent_concerns": []}}
        self.assertEqual(ab.notices("clarification", "check a.py and b.csv", rejected), [])


class NoticeRuns(AgentBase):
    def run_scenario(self, scenario, content):
        self.client = self.make_client(scenario)
        cid = self.chat()
        rid = self.start(content, cid).json()["run"]["run_id"]
        self.poll(rid, ("done",))
        return self.stored(cid)[-1]

    def test_stored_answers_carry_kind_text_rule_and_notices(self):
        ask = self.run_scenario("ask", "can you count the rows in my spreadsheet for me")
        run = ask["report"]["agent_run"]
        self.assertEqual((ask["status"], run["kind"], run["text_rule"], run["notices"]),
                         ("AGENT_CLARIFICATION", "clarification", None, []))
        xlsx = self.run_scenario("rejected_xlsx", "Show me the columns in sales.xlsx")
        run = xlsx["report"]["agent_run"]
        self.assertEqual((run["kind"], run["text_rule"], run["notices"]), ("clarification", "unsupported_extension", []))
        self.assertTrue(xlsx["content"].startswith('"sales.xlsx" is not a file type I can inspect'))
        two = self.run_scenario("two_files", "check both demo.py and sales.csv")
        self.assertEqual(two["report"]["agent_run"]["text_rule"], "one_file_per_request")
        outside = self.run_scenario("outside", "hey can u check ../server.py")
        run = outside["report"]["agent_run"]
        self.assertEqual((run["kind"], run["text_rule"]), ("clarification", "outside_workspace"))
        provider = self.run_scenario("provider", "Look up the current weather in Singapore on Google.")
        self.assertEqual(provider["report"]["agent_run"]["notices"], [ab.LIMITS_TEXT])


class StartFloor(unittest.TestCase):
    """Phase 6C.1: a run starts only with 12 GiB free; the agent's own in-run stop stays at 8 GiB."""

    def reading(self, disk, level):
        with unittest.mock.patch.object(ab, "free_gib", return_value=disk), \
                unittest.mock.patch.object(ab, "memory_pressure_level", return_value=level):
            return ab.resources()

    def test_floor_and_warning(self):
        self.assertEqual((ab.MIN_FREE_GIB, ab.WARN_FREE_GIB, ab.IN_RUN_MIN_FREE_GIB), (12.0, 15.0, 8.0))
        low = self.reading(11.9, 1)
        self.assertFalse(low["ok"])
        self.assertIn("at least 12 GiB", low["detail"])
        mid = self.reading(12.5, 1)
        self.assertTrue(mid["ok"] and mid["warning"])
        self.assertIn("below the preferred 15 GiB", mid["detail"])
        self.assertTrue(self.reading(20.0, 1)["ok"] and not self.reading(20.0, 1)["warning"])
        self.assertFalse(self.reading(40.0, 4)["ok"])


if __name__ == "__main__":
    unittest.main()
