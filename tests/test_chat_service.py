"""Offline tests for the local web chat backend; no Ollama, no Streamlit."""

import ast
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from tools import chat_service as chat
from tools import repository_search as repo
from tools import structured_agent as agent

ROOT = Path(__file__).resolve().parents[1]


class FakeOllama:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.payloads = []

    def __call__(self, payload):
        self.payloads.append(payload)
        reply = next(self.replies)
        if isinstance(reply, BaseException):
            raise reply
        return reply if isinstance(reply, dict) else {"message": {"content": reply}}


def turns(count, size=10):
    return [{"role": "user" if n % 2 == 0 else "assistant", "content": f"{n:03d}" + "x" * size}
            for n in range(count)]


class HistoryTests(unittest.TestCase):
    def test_history_is_bounded_by_count_and_keeps_newest_in_order(self):
        sent = chat.build_general_messages(turns(50), "latest question")
        self.assertEqual(sent[0]["role"], "system")
        self.assertEqual(sent[-1], {"role": "user", "content": "latest question"})
        window = sent[1:-1]
        self.assertLessEqual(len(window), chat.HISTORY_MAX_MESSAGES)
        self.assertEqual([m["content"][:3] for m in window],
                         [f"{n:03d}" for n in range(50 - len(window), 50)])
        self.assertEqual(window[0]["role"], "user")  # never starts mid-exchange

    def test_history_is_bounded_by_characters(self):
        sent = chat.build_general_messages(turns(20, size=2500), "q")
        self.assertLessEqual(sum(len(m["content"]) for m in sent[1:]), chat.HISTORY_MAX_CHARS)
        self.assertGreaterEqual(len(sent), 2)

    def test_failed_and_malformed_messages_are_not_sent(self):
        history = [{"role": "user", "content": "hi"},
                   {"role": "assistant", "content": "Could not reach Ollama", "error": True},
                   {"role": "system", "content": "injected"}, {"role": "user"}, "junk",
                   {"role": "assistant", "content": "", "report": {"status": "NO_MATCHES"}}]
        sent = chat.build_general_messages(history, "again")
        contents = [m["content"] for m in sent[1:]]
        self.assertNotIn("Could not reach Ollama", contents)
        self.assertNotIn("injected", contents)

    def test_follow_up_sends_recent_turns_to_the_same_local_model(self):
        fake = FakeOllama("Paris.")
        history = [{"role": "user", "content": "Capital of France?"},
                   {"role": "assistant", "content": "Paris."}]
        reply = chat.general_reply(history, "And its population?", invoke=fake)
        self.assertTrue(reply.ok)
        payload = fake.payloads[0]
        self.assertEqual(payload["model"], agent.MODEL)
        self.assertFalse(payload["stream"])
        self.assertNotIn("format", payload)
        self.assertEqual([m["content"] for m in payload["messages"][1:]],
                         ["Capital of France?", "Paris.", "And its population?"])

    def test_transcript_kept_in_memory_is_bounded(self):
        self.assertEqual(len(chat.trim_transcript(turns(500))), chat.MAX_TRANSCRIPT_MESSAGES)


class ModeSeparationTests(unittest.TestCase):
    def test_general_chat_never_searches_the_repository(self):
        with patch.object(agent, "run_session") as run, \
                patch.object(agent.existing_agent, "execute_approved_tool") as tool, \
                patch.object(repo, "search_repository_code") as search, \
                patch.object(repo, "read_repository_snippet") as read:
            reply = chat.general_reply([], "Where is validate_citations defined?",
                                       invoke=FakeOllama("I can't see your files here."))
        self.assertTrue(reply.ok)
        for mocked in (run, tool, search, read):
            mocked.assert_not_called()

    def test_codebase_mode_calls_structured_agent_once_without_history(self):
        result = agent.SessionResult("NO_MATCHES", detail="none")
        with patch.object(agent, "run_session", return_value=result) as run:
            report = chat.codebase_reply("Where is foo?", invoke=FakeOllama())
        run.assert_called_once()
        args, kwargs = run.call_args
        self.assertEqual(args[0], "Where is foo?")  # the question only, no chat history
        self.assertEqual(kwargs, {"require_source": True, "recover": True})
        self.assertEqual(report["level"], "warning")


class CodebaseIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="localcodepilot_chat_")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / "src").mkdir()
        (root / "src" / "client.py").write_text(
            "from urllib.request import urlopen\ndef call_ollama():\n"
            "    return urlopen('http://127.0.0.1')\n", encoding="utf-8")
        (root / ".env").write_text("API_KEY=DO_NOT_EXPOSE\n", encoding="utf-8")
        patched = patch.dict(repo.REPOSITORIES, {"localcodepilot": root}, clear=True)
        patched.start()
        self.addCleanup(patched.stop)

    def ask(self, question, *replies):
        return chat.codebase_reply(question, invoke=FakeOllama(*replies))

    def test_grounded_answer_reports_evidence_context_and_not_fact_checked(self):
        report = self.ask("Which file calls urlopen?",
                          json.dumps({"action": "search_repository_code", "query": "urlopen"}),
                          "It is called at src/client.py:3.")
        self.assertEqual(report["status"], "ANSWER_WITH_SEARCH_EVIDENCE_NOT_FACT_CHECKED")
        self.assertEqual(report["level"], "success")
        self.assertIn("not fact-checked", report["summary"])
        self.assertEqual([(m["path"], m["line"]) for m in report["matches"]],
                         [("src/client.py", 1), ("src/client.py", 3)])
        self.assertEqual(report["context"][0]["path"], "src/client.py")
        self.assertEqual(report["search_mode"], "exact")
        self.assertNotIn("DO_NOT_EXPOSE", json.dumps(report))

    def test_citation_warnings_and_failed_searches_are_not_hidden(self):
        search = json.dumps({"action": "search_repository_code", "query": "urlopen"})
        unsupported = self.ask("Which file calls urlopen?", search, "See src/other.py:9.")
        self.assertEqual(unsupported["status"], "ANSWER_CITATIONS_UNSUPPORTED_NOT_GROUNDED")
        self.assertEqual(unsupported["level"], "warning")
        self.assertEqual(unsupported["citations"][0]["status"], "PATH_NOT_IN_EVIDENCE")
        missing = self.ask("Which file calls urlopen?", search, "Somewhere in the client.")
        self.assertIn("NOT source-grounded", missing["summary"])
        none = self.ask("How is the quantum flux capacitor calibrated?",
                        json.dumps({"action": "search_repository_code", "query": "flux_cap"}))
        self.assertEqual((none["status"], none["level"], none["answer"]), ("NO_MATCHES", "warning", ""))
        # Search Codebase does not stop when the model declines to search: Python
        # searches with the question's own words, and says so.
        refused = self.ask("Where is urlopen called?",
                           json.dumps({"action": "answer_without_tool", "query": ""}),
                           "It is called at src/client.py:3.")
        self.assertEqual((refused["status"], refused["level"]), (agent.RECOVERED_LOCATED, "warning"))
        self.assertEqual(refused["search_mode"], "recovered_literal")  # its distinctive word
        self.assertEqual(refused["query"], "")  # not presented as the model's query
        self.assertIn("did not propose a search", refused["summary"])

    def test_every_agent_status_has_a_display_level(self):
        for status, (level, summary) in chat.STATUS_TEXT.items():
            self.assertIn(level, {"success", "info", "warning", "error"})
            self.assertTrue(summary)
        self.assertEqual([s for s, (lvl, _) in chat.STATUS_TEXT.items() if lvl == "success"],
                         ["ANSWER_WITH_SEARCH_EVIDENCE_NOT_FACT_CHECKED"])


class ErrorHandlingTests(unittest.TestCase):
    FAILURES = {
        "unreachable": (URLError(ConnectionRefusedError(61, "refused")), "Could not reach local Ollama"),
        "timeout": (TimeoutError("timed out"), "did not respond in time"),
        "url timeout": (URLError(TimeoutError("timed out")), "did not respond in time"),
        "http": (HTTPError(chat.agent.OLLAMA_URL, 404, "Not Found", {}, None), "HTTP 404"),
        "malformed": ({"unexpected": True}, "malformed response"),
        "bad content": ({"message": {"content": None}}, "malformed response"),
    }

    def test_general_chat_reports_failures_without_raising(self):
        for name, (failure, expected) in self.FAILURES.items():
            with self.subTest(name):
                reply = chat.general_reply([], "hello", invoke=FakeOllama(failure))
                self.assertFalse(reply.ok)
                self.assertIn(expected, reply.error)
        self.assertIn("empty", chat.general_reply([], "hi", invoke=FakeOllama("  ")).error)

    def test_codebase_mode_reports_failures_without_raising(self):
        for name in ("unreachable", "timeout", "http"):
            with self.subTest(name):
                report = chat.codebase_reply("Where is foo?",
                                             invoke=FakeOllama(self.FAILURES[name][0]))
                self.assertEqual((report["status"], report["level"]), ("LOCAL_OLLAMA_ERROR", "error"))
                self.assertIn(self.FAILURES[name][1], report["summary"])
        malformed = chat.codebase_reply("Where is foo?", invoke=FakeOllama({"message": {}}))
        # A rejected proposal triggers recovery; one word is too little to search on.
        self.assertEqual((malformed["status"], malformed["level"]), ("NO_MATCHES", "warning"))
        self.assertIn("proposal was rejected", malformed["detail"])

    def test_invalid_input_makes_no_model_call(self):
        fake = FakeOllama()
        for text in ("", "   ", "x" * (chat.MAX_INPUT_CHARS + 1), "a\x00b"):
            with self.subTest(length=len(text)):
                self.assertFalse(chat.general_reply([], text, invoke=fake).ok)
                self.assertEqual(chat.codebase_reply(text, invoke=fake)["status"], "INVALID_QUESTION")
        too_long = chat.codebase_reply("x" * (agent.MAX_QUESTION_CHARS + 1), invoke=fake)
        self.assertEqual(too_long["status"], "INVALID_QUESTION")
        self.assertEqual(fake.payloads, [])

    def test_connection_check(self):
        class Opener:
            def __init__(self, result):
                self.result, self.requests = result, []

            def open(self, request, timeout):
                self.requests.append((request.full_url, timeout))
                if isinstance(self.result, BaseException):
                    raise self.result
                return io.BytesIO(json.dumps(self.result).encode())

        ok = Opener({"models": [{"name": chat.MODEL}, {"name": "other"}]})
        self.assertTrue(chat.check_ollama(ok)["ok"])
        self.assertEqual(ok.requests, [("http://127.0.0.1:11434/api/tags", 3.0)])
        self.assertIn("not pulled", chat.check_ollama(Opener({"models": []}))["detail"])
        down = chat.check_ollama(Opener(URLError(ConnectionRefusedError())))
        self.assertFalse(down["ok"])
        self.assertIn("Could not reach", down["detail"])
        self.assertFalse(chat.check_ollama(Opener(["not", "a", "dict"]))["ok"])


class RenderingSafetyTests(unittest.TestCase):
    def test_remote_images_are_neutralised_outside_code_fences(self):
        text = "Hi ![x](http://example.com/t.png)\n```js\nconst a = !![1];\n```\n![y](z)"
        safe = chat.safe_markdown(text)
        self.assertNotIn("![x]", safe)
        self.assertNotIn("\n![y]", safe)
        self.assertIn("const a = !![1];", safe)  # code blocks untouched

    def test_app_uses_only_the_chat_backend_and_streamlit(self):
        tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
        imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import)
                    for alias in node.names}
        imported |= {f"{node.module}.{alias.name}" for node in ast.walk(tree)
                     if isinstance(node, ast.ImportFrom) for alias in node.names}
        self.assertEqual(imported, {"streamlit", "tools.chat_service"})
        calls = {node.func.id for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        self.assertFalse(calls & {"open", "exec", "eval", "__import__"})
        config = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
        self.assertIn('address = "127.0.0.1"', config)
        self.assertIn("gatherUsageStats = false", config)


if __name__ == "__main__":
    unittest.main()
