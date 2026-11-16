"""Offline Phase 4A tests. They never start Ollama or modify LocalCodePilot files."""

import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

from tools import agent_readonly as agent
from tools import repository_search as repo


@dataclass
class FakeReply:
    content: str = ""
    tool_calls: list = field(default_factory=list)
    invalid_tool_calls: list = field(default_factory=list)


class FakeBoundModel:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.histories = []

    def invoke(self, messages):
        self.histories.append(list(messages))
        return next(self.replies)


def fake_tool_message(content, call_id):
    return {"role": "tool", "content": content, "tool_call_id": call_id}


class ReadOnlyAgentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="localcodepilot_agent_")
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / "src").mkdir()
        (root / "src" / "api.py").write_text(
            "def send():\n    return 'urlopen'\n", encoding="utf-8"
        )
        (root / ".env").write_text("DO_NOT_READ=secret\n", encoding="utf-8")
        patched = patch.dict(repo.REPOSITORIES, {"localcodepilot": root}, clear=True)
        patched.start()
        self.addCleanup(patched.stop)

    def test_approved_search_and_read(self):
        match = agent.execute_approved_tool("search_repository_code", {"query": "urlopen"})
        self.assertIn('"path": "src/api.py"', match)
        snippet = agent.execute_approved_tool(
            "read_repository_snippet", {"path": "src/api.py", "start_line": 1, "end_line": 2}
        )
        self.assertIn('"line": 2', snippet)
        listing = agent.execute_approved_tool("list_repository_files", {})
        self.assertIn("src/api.py", listing)
        self.assertNotIn(".env", listing)

    def test_unknown_tool_denied(self):
        with self.assertRaises(PermissionError):
            agent.execute_approved_tool("run_shell", {"command": "ls"})

    def test_extra_arguments_and_repo_change_denied(self):
        with self.assertRaises(PermissionError):
            agent.execute_approved_tool("search_repository_code", {"query": "x", "repository": "other"})
        with self.assertRaises(PermissionError):
            agent.execute_approved_tool("list_repository_files", {"path": "/"})

    def test_traversal_hidden_and_writes_denied(self):
        for path in ("../private.py", ".env", "/etc/passwd"):
            with self.subTest(path=path), self.assertRaises(PermissionError):
                agent.execute_approved_tool(
                    "read_repository_snippet", {"path": path, "start_line": 1, "end_line": 1}
                )
        with self.assertRaises(PermissionError):
            agent.execute_approved_tool("write_file", {"path": "src/api.py", "text": "overwrite"})

    def test_argument_types_and_limits(self):
        for bad in (True, 0, 99, "4"):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                agent.execute_approved_tool("search_repository_code", {"query": "foo", "limit": bad})
        with self.assertRaises(ValueError):
            agent.execute_approved_tool(
                "read_repository_snippet", {"path": "src/api.py", "start_line": 1, "end_line": 30}
            )

    def test_model_selects_tool_then_answers(self):
        fake = FakeBoundModel([
            FakeReply(tool_calls=[{"name": "search_repository_code", "args": {"query": "urlopen"}, "id": "tool-A"}]),
            FakeReply(content="Located src/api.py:2."),
        ])
        result = agent.run_session("Where is urlopen?", fake, fake_tool_message)
        self.assertEqual(result.status, "ANSWER_WITH_TOOL_EVIDENCE")
        self.assertEqual(len(result.calls), 1)
        self.assertEqual(fake.histories[1][-1]["tool_call_id"], "tool-A")
        self.assertIn('"line": 2', fake.histories[1][-1]["content"])

    def test_model_without_tool_is_not_grounded(self):
        fake = FakeBoundModel([FakeReply(content="I saw this in the code.")])
        result = agent.run_session("Where?", fake, fake_tool_message)
        self.assertEqual(result.status, "NO_TOOL_CALL")
        self.assertFalse(result.calls)

    def test_model_unknown_tool_fails_closed(self):
        fake = FakeBoundModel([
            FakeReply(tool_calls=[{"name": "run_shell", "args": {"command": "rm -rf /"}, "id": "x"}])
        ])
        result = agent.run_session("Run shell", fake, fake_tool_message)
        self.assertEqual(result.status, "TOOL_REJECTED")
        self.assertEqual(result.calls, [])

    def test_invalid_tool_call_reported(self):
        fake = FakeBoundModel([FakeReply(invalid_tool_calls=[{"name": "oops"}])])
        result = agent.run_session("Find src", fake, fake_tool_message)
        self.assertEqual(result.status, "MALFORMED_TOOL_CALL")

    def test_tool_count_budget(self):
        calls = [{"name": "list_repository_files", "args": {}, "id": str(i)} for i in range(5)]
        fake = FakeBoundModel([FakeReply(tool_calls=calls)])
        result = agent.run_session("List files", fake, fake_tool_message)
        self.assertEqual(result.status, "TOOL_BUDGET_EXCEEDED")
        self.assertFalse(result.calls)

    def test_agent_tools_cannot_reach_benchmark_answer_key(self):
        root = repo.REPOSITORIES["localcodepilot"]
        (root / "evals").mkdir()
        (root / "evals" / "benchmark_v1.json").write_text(
            '{"target": "urlopen answer key"}\n', encoding="utf-8"
        )
        found = agent.execute_approved_tool("search_repository_code", {"query": "urlopen"})
        self.assertNotIn("evals/", found)
        self.assertNotIn("answer key", found)
        self.assertIn('"path": "src/api.py"', found)
        self.assertNotIn("evals/", agent.execute_approved_tool("list_repository_files", {}))
        with self.assertRaises(PermissionError):
            agent.execute_approved_tool(
                "read_repository_snippet",
                {"path": "evals/benchmark_v1.json", "start_line": 1, "end_line": 1},
            )


if __name__ == "__main__":
    unittest.main()
