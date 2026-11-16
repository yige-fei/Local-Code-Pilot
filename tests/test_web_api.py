"""Offline tests for the web API and SQLite chat history (no Ollama, no network)."""

import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

try:  # starlette ships with the project venv (Streamlit dependency), not system Python
    from starlette.testclient import TestClient
    from server import api, storage
except ImportError:  # pragma: no cover
    raise unittest.SkipTest("starlette is not installed; run with .venv/bin/python")
from tools import chat_service as chat
from tools import repository_search as repo

CODING = api.CODING_MODEL
OTHER = "llama3.2:3b"


class FakeModels:
    def __init__(self, ok=True):
        self.ok = ok

    def snapshot(self, refresh=False):
        models = [{"name": CODING, "label": api.model_label(CODING), "supported": True, "coding": True},
                  {"name": OTHER, "label": "llama3.2", "supported": True, "coding": False},
                  {"name": "nomic-embed-text:latest", "label": "nomic", "supported": False, "coding": False}]
        return {"ok": self.ok, "detail": "stub", "models": models}


class ScriptedModel:
    def __init__(self, *replies):
        self.replies, self.payloads = list(replies), []

    def __call__(self, payload):
        self.payloads.append(payload)
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return {"message": {"content": reply}}


class Base(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="localcodepilot_web_")
        self.addCleanup(temporary.cleanup)
        self.db = Path(temporary.name) / "data" / "chats.sqlite3"
        self.model = ScriptedModel()
        self.client = self.make_client()

    def make_client(self):
        app = api.create_app(storage.ChatStore(self.db), FakeModels(), self.model, static_dir=None)
        return TestClient(app, base_url="http://127.0.0.1:8765")

    def new_chat(self):
        response = self.client.post("/api/conversations", json={})
        self.assertEqual(response.status_code, 201)
        return response.json()["id"]

    def send(self, cid, content, function="general", **extra):
        return self.client.post(f"/api/conversations/{cid}/messages",
                                json={"content": content, "function": function, **extra})


class StorageTests(Base):
    def test_history_survives_a_restart_and_lists_newest_first(self):
        store = storage.ChatStore(self.db)
        first, second = store.create(), store.create("Second")
        store.add_message(first["id"], "user", "hello there\nmore", "general", retitle=True)
        again = storage.ChatStore(self.db)  # a new process opening the same file
        listed = again.list_conversations()
        self.assertEqual([c["id"] for c in listed], [first["id"], second["id"]])  # updated last = first
        self.assertEqual(listed[0]["title"], "hello there")  # titled from the first message
        self.assertEqual(again.get(first["id"])["messages"][0]["content"], "hello there\nmore")
        self.assertEqual(stat.S_IMODE(os.stat(self.db).st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(os.stat(self.db.parent).st_mode), 0o700)

    def test_rename_delete_cascade_and_repository_location_refused(self):
        store = storage.ChatStore(self.db)
        chat_row = store.create()
        store.add_message(chat_row["id"], "user", "x", "search")
        self.assertEqual(store.rename(chat_row["id"], "  Renamed\n\x07title ")["title"], "Renamed title")
        with self.assertRaises(ValueError):
            store.rename(chat_row["id"], "   ")
        self.assertTrue(store.delete(chat_row["id"]))
        self.assertIsNone(store.get(chat_row["id"]))
        with store._connect() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM messages").fetchone()[0], 0)
        with self.assertRaises(ValueError):
            storage.ChatStore(storage.REPOSITORY_ROOT / "chats.sqlite3")


class ConversationApiTests(Base):
    def test_send_receive_switch_rename_delete(self):
        self.model.replies = ["Hi! How can I help?", "Second answer."]
        a, b = self.new_chat(), self.new_chat()
        reply = self.send(a, "Hello", model=OTHER)
        self.assertEqual(reply.status_code, 200, reply.text)
        body = reply.json()
        self.assertEqual(body["assistant"]["content"], "Hi! How can I help?")
        self.assertEqual((body["assistant"]["model"], body["assistant"]["function"]), (OTHER, "general"))
        self.assertEqual(self.model.payloads[0]["model"], OTHER)  # the model choice reached Ollama
        self.assertEqual(body["conversation"]["title"], "Hello")
        self.send(b, "Other chat")
        # Switching back shows the first chat intact; newest activity first.
        self.assertEqual([m["content"] for m in self.client.get(f"/api/conversations/{a}").json()["messages"]],
                         ["Hello", "Hi! How can I help?"])
        self.assertEqual([c["id"] for c in self.client.get("/api/conversations").json()], [b, a])
        renamed = self.client.patch(f"/api/conversations/{a}", json={"title": "Greeting"})
        self.assertEqual(renamed.json()["title"], "Greeting")
        self.assertEqual(self.client.delete(f"/api/conversations/{a}").status_code, 204)
        self.assertEqual(self.client.get(f"/api/conversations/{a}").status_code, 404)
        # A restart (new app over the same database) still has chat b.
        self.client = self.make_client()
        self.assertEqual([c["id"] for c in self.client.get("/api/conversations").json()], [b])

    def test_general_history_is_sent_but_coding_turns_are_not(self):
        self.model.replies = ["First.", "Second."]
        cid = self.new_chat()
        self.send(cid, "Remember the number 7.")
        with patch.object(chat, "search_reply", return_value={"status": "NO_MATCHES", "level": "warning",
                                                                "summary": "none", "answer": ""}):
            self.send(cid, "Where is foo?", "search")
        self.send(cid, "What number?")
        sent = [m["content"] for m in self.model.payloads[1]["messages"]]
        self.assertIn("Remember the number 7.", sent)
        self.assertNotIn("Where is foo?", sent)

    def test_functions_map_to_the_existing_backend_with_the_validated_model(self):
        cid = self.new_chat()
        report = {"status": "S", "level": "info", "summary": "ok", "answer": "A", "citations": []}
        for function, name in (("search", "search_reply"), ("investigate", "investigate_reply"),
                               ("debug", "debug_reply")):
            with patch.object(chat, name, return_value=dict(report)) as handler:
                body = self.send(cid, "question?", function).json()
            handler.assert_called_once()
            self.assertEqual(handler.call_args.args[0], "question?")
            self.assertEqual((body["assistant"]["model"], body["assistant"]["function"]), (CODING, function))
            self.assertEqual(body["assistant"]["report"]["status"], "S")
            self.assertNotIn("answer", body["assistant"]["report"])  # not stored twice
        self.assertEqual(self.send(cid, "q", "search", model=OTHER).status_code, 422)
        self.assertIn("validated model", self.send(cid, "q", "debug", model=OTHER).json()["error"])

    def test_real_debug_pipeline_runs_through_the_api(self):
        traceback = ('Traceback (most recent call last):\n'
                     '  File "tools/chat_service.py", line 1, in <module>\n'
                     'ValueError: boom\n')
        self.model.replies = ["## Root cause\nSee tools/chat_service.py:1.\n## Suggested fix\nCheck it.\n"]
        cid = self.new_chat()
        body = self.send(cid, traceback, "debug").json()
        self.assertTrue(body["user"]["report"]["traceback"])
        report = body["assistant"]["report"]
        self.assertTrue(report["debug"])
        self.assertIn("DEBUG FACTS", report["facts_text"])
        self.assertEqual(len(self.model.payloads), 1)

    def test_validation_and_model_checks(self):
        cid = self.new_chat()
        for payload, code in (({"content": "", "function": "general"}, 422),
                              ({"content": "x", "function": "shell"}, 422),
                              ({"content": "x" * 501, "function": "search"}, 422),
                              ({"content": "x" * (chat.MAX_INPUT_CHARS + 1), "function": "general"}, 422),
                              ({"content": "x", "function": "general", "model": "missing:1b"}, 422),
                              ({"content": "x", "function": "general",
                                "model": "nomic-embed-text:latest"}, 422)):
            self.assertEqual(self.client.post(f"/api/conversations/{cid}/messages", json=payload).status_code,
                             code, payload)
        self.assertEqual(self.client.get(f"/api/conversations/{cid}").json()["messages"], [])
        self.assertEqual(self.send("0" * 32, "x").status_code, 404)
        self.assertEqual(self.client.get("/api/conversations/../etc").status_code, 404)

    def test_model_errors_keep_the_conversation(self):
        self.model.replies = ["Fine.", URLError(ConnectionRefusedError(61, "refused")), RuntimeError("x")]
        cid = self.new_chat()
        self.send(cid, "one")
        failed = self.send(cid, "two").json()["assistant"]
        self.assertTrue(failed["error"])
        self.assertIn("Could not reach local Ollama", failed["content"])
        with patch.object(chat, "search_reply", side_effect=RuntimeError("boom")):
            crashed = self.send(cid, "three", "search")
        self.assertEqual(crashed.status_code, 200)
        self.assertEqual(crashed.json()["assistant"]["status"], "UNEXPECTED_ERROR")
        messages = self.client.get(f"/api/conversations/{cid}").json()["messages"]
        self.assertEqual([m["content"] for m in messages if m["role"] == "user"], ["one", "two", "three"])

    def test_unreachable_ollama_is_recorded_not_rejected(self):
        self.client = TestClient(api.create_app(storage.ChatStore(self.db), FakeModels(ok=False), self.model,
                                                static_dir=None), base_url="http://127.0.0.1:8765")
        self.client.app.state.turns.models.snapshot = lambda refresh=False: {"ok": False, "detail": "down",
                                                                            "models": []}
        self.model.replies = [URLError(ConnectionRefusedError(61, "refused"))]
        cid = self.new_chat()
        body = self.send(cid, "hello?").json()
        self.assertTrue(body["assistant"]["error"])
        self.assertIn("Could not reach local Ollama", body["assistant"]["content"])
        self.assertEqual(body["user"]["content"], "hello?")

    def test_status_lists_models_and_limits(self):
        status = self.client.get("/api/status").json()
        self.assertEqual(status["coding_model"], CODING)
        self.assertEqual(status["limits"]["debug"], chat.MAX_DEBUG_INPUT_CHARS)
        self.assertEqual([m["supported"] for m in status["models"]], [True, True, False])
        self.assertEqual(api.model_label(CODING), "Qwen2.5-Coder-3B-Instruct")


class SecurityTests(Base):
    def test_host_origin_content_type_and_size_guards(self):
        evil_host = TestClient(self.client.app, base_url="http://evil.example")
        self.assertEqual(evil_host.get("/api/conversations").status_code, 400)  # DNS rebinding
        self.assertEqual(self.client.post("/api/conversations", json={},
                                          headers={"Origin": "http://evil.example"}).status_code, 403)
        self.assertEqual(self.client.post("/api/conversations", json={},
                                          headers={"Sec-Fetch-Site": "cross-site"}).status_code, 403)
        self.assertEqual(self.client.post("/api/conversations", json={},
                                          headers={"Origin": "http://127.0.0.1:5173"}).status_code, 201)
        self.assertEqual(self.client.post("/api/conversations", content="title=x",
                                          headers={"Content-Type": "application/x-www-form-urlencoded"}
                                          ).status_code, 415)
        cid = self.new_chat()
        self.assertEqual(self.client.post(f"/api/conversations/{cid}/messages", content=b"x" * 70000,
                                          headers={"Content-Type": "application/json"}).status_code, 413)
        preflight = self.client.options("/api/conversations", headers={
            "Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
        self.assertNotIn("access-control-allow-origin", preflight.headers)
        response = self.client.get("/api/conversations")
        self.assertEqual(response.headers["x-content-type-options"], "nosniff")
        self.assertIn("frame-ancestors 'none'", response.headers["content-security-policy"])

    def test_no_filesystem_or_execution_endpoints(self):
        for path in ("/api/files", "/api/read?path=/etc/passwd", "/api/exec", "/api/shell"):
            self.assertEqual(self.client.get(path).status_code, 404, path)
        self.assertEqual(self.client.post("/api/exec", json={"cmd": "ls"}).status_code, 404)

    def test_busy_conversation_is_refused(self):
        cid = self.new_chat()
        self.client.app.state.turns._busy.add(cid)
        self.assertEqual(self.send(cid, "x").status_code, 409)


class SearchedChat(Base):
    """A chat holding one source-first Search Codebase answer over the synthetic repository."""

    def setUp(self):
        super().setUp()
        from tests.test_code_locator import ARCHIVE, ARCHIVE_QUESTION, FILES
        temporary = tempfile.TemporaryDirectory(prefix="localcodepilot_viewapi_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "repo"
        for relative, text in {**FILES, **ARCHIVE}.items():
            (self.root / relative).parent.mkdir(parents=True, exist_ok=True)
            (self.root / relative).write_text(text, encoding="utf-8")
        patched = patch.dict(repo.REPOSITORIES, {"localcodepilot": self.root}, clear=True)
        patched.start()
        self.addCleanup(patched.stop)
        self.cid = self.new_chat()
        turn = self.send(self.cid, ARCHIVE_QUESTION, "search").json()
        self.mid, self.user_mid = turn["assistant"]["id"], turn["user"]["id"]
        self.others = turn["assistant"]["report"]["others"]

    def url(self, n, mid=None, cid=None):
        return f"/api/conversations/{cid or self.cid}/messages/{mid or self.mid}/locations/{n}"


class ViewCodeApiTests(SearchedChat):
    """GET /api/conversations/{cid}/messages/{mid}/locations/{n}: ids only; the path comes from the stored answer."""

    def test_listed_location_opens_with_the_real_lines(self):
        self.assertGreaterEqual(len(self.others), 3)
        stored = self.client.get(f"/api/conversations/{self.cid}").json()["messages"][-1]["report"]["others"]
        self.assertEqual(stored, self.others)   # kept with the chat history
        for o in self.others:
            with patch.object(repo, "read_repository_snippet", wraps=repo.read_repository_snippet) as reader:
                response = self.client.get(self.url(o["n"]))
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["status"], "SOURCE_SHOWN")
            self.assertEqual((body["path"], body["start_line"]), (o["path"], o["line"]))
            self.assertLessEqual(len(body["rows"]), 20)
            self.assertLessEqual(reader.call_count, 2)
            lines = (self.root / o["path"]).read_text(encoding="utf-8").splitlines()
            for row in body["rows"]:
                self.assertEqual(row["text"], lines[row["line"] - 1])

    def test_browser_cannot_choose_what_is_read(self):
        first = self.client.get(self.url(1)).json()
        self.assertEqual(self.client.get(self.url(1) + "?path=.env&line=1").json(), first)  # extra input ignored
        general = self.send(self.cid, "hello", "general")
        self.assertEqual(general.status_code, 200)
        other_cid = self.new_chat()
        for url in (self.url(0), self.url(len(self.others) + 1), self.url(6), self.url(99),
                    self.url(1, mid=self.user_mid), self.url(1, mid=general.json()["assistant"]["id"]),
                    self.url(1, mid=999999), self.url(1, cid=other_cid), self.url(1, cid="0" * 32),
                    f"/api/conversations/{self.cid}/messages/abc/locations/1",
                    f"/api/conversations/{self.cid}/messages/{self.mid}/locations/-1",
                    f"/api/conversations/../messages/{self.mid}/locations/1"):
            self.assertEqual(self.client.get(url).status_code, 404, url)
        self.assertEqual(self.client.post(self.url(1), json={}).status_code, 405)
        self.assertEqual(self.client.get(self.url(1), headers={"Sec-Fetch-Site": "cross-site"}).status_code, 403)

    def test_tampered_stored_locations_are_still_guarded(self):
        import json, sqlite3
        db = sqlite3.connect(self.db)
        report = json.loads(db.execute("SELECT report FROM messages WHERE id = ?", (self.mid,)).fetchone()[0])
        for path in (".env", "secrets.py", "evals/answers.py", "../outside.py", "/etc/passwd"):
            report["others"][0] = {**self.others[0], "path": path, "line": 1}
            db.execute("UPDATE messages SET report = ? WHERE id = ?", (json.dumps(report), self.mid))
            db.commit()
            body = self.client.get(self.url(1)).json()
            self.assertEqual(body["status"], "SOURCE_UNAVAILABLE", path)
            self.assertNotIn("rows", body)
        report["others"][0] = self.others[0]   # a valid search report attached to other messages is not served
        general = self.send(self.cid, "hello", "general").json()["assistant"]["id"]
        for mid in (self.user_mid, general):
            db.execute("UPDATE messages SET report = ? WHERE id = ?", (json.dumps(report), mid))
            db.commit()
            self.assertEqual(self.client.get(self.url(1, mid=mid)).status_code, 404, mid)
        db.close()

    def test_stale_and_deleted_locations_are_refused(self):
        first, second = self.others[0], self.others[1]
        path = self.root / first["path"]
        path.write_text("# moved down\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
        body = self.client.get(self.url(first["n"])).json()
        self.assertEqual(body["status"], "SOURCE_CHANGED")
        self.assertIn("changed since the search", body["detail"])
        (self.root / second["path"]).unlink()
        self.assertEqual(self.client.get(self.url(second["n"])).json()["status"], "SOURCE_UNAVAILABLE")


class ExplainApiTests(SearchedChat):
    """POST /api/conversations/{cid}/messages/{mid}/{excerpts|locations}/{n}/explain: ids only, the
    stored selection is re-read and re-checked, then one model call; refusals store nothing."""

    def setUp(self):
        super().setUp()
        self.context = self.client.get(f"/api/conversations/{self.cid}").json()["messages"][-1]["report"]["context"]

    def explain(self, kind, n, mid=None, cid=None, **kwargs):
        kwargs.setdefault("json", {})
        return self.client.post(f"/api/conversations/{cid or self.cid}/messages/{mid or self.mid}/{kind}/{n}/explain",
                                **kwargs)

    def messages(self):
        return self.client.get(f"/api/conversations/{self.cid}").json()["messages"]

    def test_explanation_of_an_excerpt_and_a_location_is_stored_in_the_chat(self):
        before = self.messages()
        self.model.replies += ["It filters reports (reports/archive_two.py:2). Callers are not shown.",
                               "It archives one report (reports/archive_one.py:2). Not verified: its callers."]
        excerpt = next(n for n, c in enumerate(self.context, 1) if c["path"] == "reports/archive_two.py")
        location = next(o["n"] for o in self.others if o["path"] == "reports/archive_one.py")
        first = self.explain("excerpts", excerpt, json={"path": ".env", "rows": "forged"})   # body is ignored
        second = self.explain("locations", location)
        self.assertEqual((first.status_code, second.status_code), (200, 200))
        self.assertEqual(len(self.model.payloads), 2)                                  # one call per click
        self.assertNotIn("UPLOAD_SECRET", str(self.model.payloads))
        self.assertIn("reports/archive_two.py:2|     return [r for r in reports", self.model.payloads[0]["messages"][1]["content"])
        self.assertIn("reports/archive_one.py:1| def archive_report(report):", self.model.payloads[1]["messages"][1]["content"])
        turn = first.json()
        self.assertEqual(turn["user"]["content"], "Explain this code: archive_old_reports · reports/archive_two.py lines 1–2")
        self.assertEqual(turn["user"]["report"], {"explain_request": {"message_id": self.mid, "kind": "excerpt", "n": excerpt}})
        report = turn["assistant"]["report"]
        self.assertEqual((turn["assistant"]["function"], turn["assistant"]["model"]), ("search", CODING))
        self.assertEqual((report["status"], report["model_calls"], report["search_calls"]),
                         ("SELECTED_CODE_EXPLAINED_NOT_FACT_CHECKED", 1, 0))
        self.assertEqual({k: report["selection"][k] for k in ("path", "start_line", "end_line", "name", "complete")},
                         {"path": "reports/archive_two.py", "start_line": 1, "end_line": 2,
                          "name": "archive_old_reports", "complete": True})
        self.assertEqual(report["context"][0]["kind"], "selected_source")
        after = self.messages()                                         # persisted, in order, search unchanged
        self.assertEqual(after[:len(before)], before)
        self.assertEqual([m["role"] for m in after[len(before):]], ["user", "assistant"] * 2)
        self.assertEqual(after[-1]["report"]["selection"]["kind"], "location")
        self.assertNotIn("others", report)
        self.assertEqual(self.client.get(self.url(1)).json()["status"], "SOURCE_SHOWN")   # View code unaffected
        for kind in ("excerpts", "locations"):                          # an explanation is not a selection source
            self.assertEqual(self.explain(kind, 1, mid=after[-1]["id"]).status_code, 404)

    def test_forged_and_invalid_selections_never_reach_the_model(self):
        general = self.send(self.cid, "hello", "general")
        self.model.payloads.clear()
        other_cid = self.new_chat()
        count = len(self.messages())
        for kind, n, kwargs in (("excerpts", 0, {}), ("excerpts", len(self.context) + 1, {}), ("excerpts", 4, {}),
                                ("locations", 0, {}), ("locations", len(self.others) + 1, {}), ("locations", 6, {}),
                                ("excerpts", 1, {"mid": self.user_mid}), ("locations", 1, {"mid": self.user_mid}),
                                ("excerpts", 1, {"mid": general.json()["assistant"]["id"]}), ("excerpts", 1, {"mid": 999999}),
                                ("excerpts", 1, {"cid": other_cid}), ("excerpts", 1, {"cid": "0" * 32}),
                                ("files", 1, {}), ("..", 1, {}), ("paths", 1, {})):
            self.assertEqual(self.explain(kind, n, **kwargs).status_code, 404, (kind, n, kwargs))
        base = f"/api/conversations/{self.cid}/messages/{self.mid}/excerpts/1/explain"
        self.assertEqual(self.client.get(base).status_code, 405)
        self.assertEqual(self.client.post(base, content=b"{}", headers={"Content-Type": "text/plain"}).status_code, 415)
        self.assertEqual(self.client.post(base, json=[]).status_code, 400)
        self.assertEqual(self.client.post(base, json={}, headers={"Origin": "http://evil.example"}).status_code, 403)
        self.assertEqual(self.client.post(base, json={}, headers={"Sec-Fetch-Site": "cross-site"}).status_code, 403)
        self.assertEqual(self.client.post(f"/api/conversations/{self.cid}/messages/abc/excerpts/1/explain", json={}).status_code, 404)
        self.assertEqual(self.client.post(f"/api/conversations/{self.cid}/messages/{self.mid}/excerpts/-1/explain", json={}).status_code, 404)
        self.app_turns()._busy.add(self.cid)                            # one answer at a time per chat
        self.assertEqual(self.explain("excerpts", 1).status_code, 409)
        self.app_turns()._busy.discard(self.cid)
        self.assertEqual((self.model.payloads, len(self.messages())), ([], count))

    def app_turns(self):
        return self.client.app.state.turns

    def test_tampered_stored_selections_are_still_guarded(self):
        import json, sqlite3
        db = sqlite3.connect(self.db)
        report = json.loads(db.execute("SELECT report FROM messages WHERE id = ?", (self.mid,)).fetchone()[0])
        count = len(self.messages())
        for path in (".env", "secrets.py", "evals/answers.py", "../outside.py", "/etc/passwd"):
            report["context"][0] = {**self.context[0], "path": path, "anchor_line": 1, "text": "1| x", "name": None}
            report["others"][0] = {**self.others[0], "path": path, "line": 1}
            db.execute("UPDATE messages SET report = ? WHERE id = ?", (json.dumps(report), self.mid))
            db.commit()
            for kind in ("excerpts", "locations"):
                response = self.explain(kind, 1)
                self.assertEqual(response.status_code, 409, (kind, path))
                self.assertIn("can no longer be read", response.json()["error"])
        report["context"][0] = {**self.context[0], "text": "1| def archive_old_reports(reports):\n2|     return []"}
        db.execute("UPDATE messages SET report = ? WHERE id = ?", (json.dumps(report), self.mid))
        db.commit()
        db.close()
        self.assertIn("changed since the search", self.explain("excerpts", 1).json()["error"])   # forged source text
        self.assertEqual((self.model.payloads, len(self.messages())), ([], count))

    def test_only_excerpts_of_assistant_search_answers_are_served(self):
        import json, sqlite3
        db = sqlite3.connect(self.db)
        report = json.loads(db.execute("SELECT report FROM messages WHERE id = ?", (self.mid,)).fetchone()[0])
        general = self.send(self.cid, "hello", "general").json()["assistant"]["id"]
        self.model.payloads.clear()
        for mid in (self.user_mid, general):        # a valid search report attached to other messages
            db.execute("UPDATE messages SET report = ? WHERE id = ?", (json.dumps(report), mid))
            db.commit()
            self.assertEqual(self.explain("excerpts", 1, mid=mid).status_code, 404, mid)
        report["context"][0]["kind"] = "selected_source"   # only excerpts the search itself retrieved
        db.execute("UPDATE messages SET report = ? WHERE id = ?", (json.dumps(report), self.mid))
        db.commit()
        db.close()
        self.assertEqual(self.explain("excerpts", 1).status_code, 404)
        self.assertEqual(self.model.payloads, [])

    def test_stale_and_deleted_selections_are_refused_before_any_model_call(self):
        count = len(self.messages())
        path = self.root / self.context[0]["path"]
        original = path.read_text(encoding="utf-8")
        path.write_text("# moved down\n" + original, encoding="utf-8")
        response = self.explain("excerpts", 1)
        self.assertEqual(response.status_code, 409)
        self.assertIn("changed since the search", response.json()["error"])
        path.unlink()
        self.assertIn("can no longer be read", self.explain("excerpts", 1).json()["error"])
        listed = self.root / self.others[0]["path"]
        listed.write_text(listed.read_text(encoding="utf-8").replace("def ", "def renamed_", 1), encoding="utf-8")
        self.assertIn("changed since the search", self.explain("locations", 1).json()["error"])
        self.assertEqual((self.model.payloads, len(self.messages())), ([], count))

    def test_model_failure_is_recorded_without_a_retry_that_would_search(self):
        self.model.replies.append(URLError(ConnectionRefusedError(61, "refused")))
        turn = self.explain("excerpts", 1).json()
        self.assertEqual((turn["assistant"]["status"], turn["assistant"]["error"]), ("LOCAL_OLLAMA_ERROR", True))
        self.assertIn("Explain this code again", turn["assistant"]["report"]["summary"])
        self.assertEqual(turn["user"]["report"]["explain_request"]["kind"], "excerpt")


if __name__ == "__main__":
    unittest.main()
