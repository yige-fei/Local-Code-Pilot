"""Offline tests for the read-only Phase 4B benchmark (no real Ollama)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# This mirrors existing test imports and uses the project's explicit root.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import benchmark_agent as benchmark  # noqa: E402


class BenchmarkTests(unittest.TestCase):
    def test_fixed_dataset_has_16_distinct_cases(self):
        cases = benchmark.load_cases()
        self.assertEqual(len(cases), 16)
        self.assertEqual(len({c["id"] for c in cases}), 16)
        self.assertTrue(any(c["expected_action"] == "answer_without_tool" for c in cases))
        self.assertTrue(any(c["expected_action"] == "search_repository_code" for c in cases))

    def test_reject_bad_dataset_without_model_calls(self):
        cases = benchmark.load_cases()
        cases[0]["id"] = cases[1]["id"]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.json"
            path.write_text(json.dumps({"version": 1, "cases": cases}), encoding="utf-8")
            with self.assertRaises(ValueError):
                benchmark.load_cases(path)

    def test_reject_extra_fields_in_case(self):
        cases = benchmark.load_cases()
        cases[0]["secret_flag"] = True
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.json"
            path.write_text(json.dumps({"version": 1, "cases": cases}), encoding="utf-8")
            with self.assertRaises(ValueError):
                benchmark.load_cases(path)

    def test_target_matches_only_expected_file(self):
        case = {"target": {"path": "model_client.py", "text": "urlopen(request"}}
        self.assertFalse(benchmark.target_in_matches(case, [
            {"path": "tests/test_fake.py", "kind": "content", "text": "urlopen(request"}
        ]))
        self.assertTrue(benchmark.target_in_matches(case, [
            {"path": "model_client.py", "kind": "content", "text": "urlopen(request, timeout=120)"}
        ]))

    def test_fixtures_do_not_run_model(self):
        cases = [{"id": "X", "expected_action": "search_repository_code", "target": {
            "path": "model_client.py", "text": "urlopen(request"}}]
        mock_search = {"matches": [{"path": "model_client.py", "kind": "content",
                                    "text": "with urlopen(request, timeout=120)"}], "truncated": False}
        with patch.object(benchmark.repository_search, "search_repository_code", return_value=mock_search) as call:
            checked = benchmark.check_fixtures(cases)
        self.assertEqual(checked[0][1], "PASS")
        call.assert_called_once_with("urlopen(request", repository="localcodepilot", limit=30)

    def test_truncated_fixture_miss_is_inconclusive(self):
        case = [{"id": "X", "expected_action": "search_repository_code",
                 "target": {"path": "model_client.py", "text": "urlopen(request"}}]
        with patch.object(benchmark.repository_search, "search_repository_code",
                          return_value={"matches": [], "truncated": True}):
            self.assertEqual(benchmark.check_fixtures(case)[0][1], "INCONCLUSIVE")

    def test_live_search_retrieved_target_and_metadata(self):
        case = {"id": "S01", "question": "Which file calls urlopen?",
                "expected_action": "search_repository_code",
                "target": {"path": "model_client.py", "text": "with urlopen(request"}}
        search_result = {"matches": [{"path": "model_client.py", "line": 37,
                                      "kind": "content", "text": "with urlopen(request, timeout=120)"}],
                         "truncated": False}
        responses = iter([
            {"message": {"content": '{"action":"search_repository_code","query":"urlopen"}'},
             "done_reason": "stop", "prompt_eval_count": 30, "eval_count": 15,
             "total_duration": 2_000_000_000},
            {"message": {"content": "Found in model_client.py:37"},
             "done_reason": "stop", "prompt_eval_count": 120, "eval_count": 35},
        ])
        with patch.object(benchmark.structured_agent.existing_agent, "execute_approved_tool",
                          return_value=json.dumps(search_result)) as tool:
            result = benchmark.evaluate_case(case, invoke=lambda payload: next(responses))
        self.assertEqual(result["status"], "ANSWER_WITH_SEARCH_EVIDENCE_NOT_FACT_CHECKED")
        self.assertTrue(result["route_correct"])
        self.assertEqual(result["retrieval"], "TARGET_RETRIEVED")
        self.assertEqual(len(result["metrics"]), 2)
        self.assertEqual(result["metrics"][0]["prompt_tokens"], 30)
        tool.assert_called_once()

    def test_live_missed_target_is_not_a_pass(self):
        case = {"id": "S01", "question": "Which file calls urlopen?",
                "expected_action": "search_repository_code",
                "target": {"path": "model_client.py", "text": "with urlopen(request"}}
        search_result = {"matches": [{"path": "tests/test_x.py", "kind": "content",
                                      "text": "urlopen"}], "truncated": True}
        responses = iter([
            {"message": {"content": '{"action":"search_repository_code","query":"urlopen"}'}},
            {"message": {"content": "Likely in model_client.py"}},
        ])
        with patch.object(benchmark.structured_agent.existing_agent, "execute_approved_tool",
                          return_value=json.dumps(search_result)):
            result = benchmark.evaluate_case(case, invoke=lambda payload: next(responses))
        self.assertEqual(result["retrieval"], "TARGET_NOT_IN_RESULTS_TRUNCATED")
        self.assertTrue(result["route_correct"])

    def test_wrong_router_choice_is_not_counted(self):
        case = {"id": "S01", "question": "Which file calls urlopen?",
                "expected_action": "search_repository_code",
                "target": {"path": "model_client.py", "text": "urlopen(request"}}
        result = benchmark.evaluate_case(case, invoke=lambda payload: {
            "message": {"content": '{"action":"answer_without_tool","query":""}'}})
        self.assertFalse(result["route_correct"])
        self.assertEqual(result["status"], "SOURCE_REQUIRED")
        self.assertEqual(result["retrieval"], "NOT_EXECUTED")
        self.assertEqual(len(result["metrics"]), 1)

    def test_general_case_does_not_search(self):
        case = {"id": "G01", "question": "What is 2+2?",
                "expected_action": "answer_without_tool"}
        responses = iter([
            {"message": {"content": '{"action":"answer_without_tool","query":""}'}},
            {"message": {"content": "4"}},
        ])
        with patch.object(benchmark.structured_agent.existing_agent, "execute_approved_tool") as dispatch:
            result = benchmark.evaluate_case(case, invoke=lambda payload: next(responses))
        self.assertTrue(result["route_correct"])
        self.assertEqual(result["retrieval"], "N/A")
        dispatch.assert_not_called()

    def test_metrics_missing_fields_do_not_invent_values(self):
        result = benchmark.sample_metrics({"message": {}}, "routing", 1.234)
        self.assertIsNone(result["done_reason"])
        self.assertIsNone(result["prompt_tokens"])
        self.assertEqual(result["wall_seconds"], 1.23)

    def test_live_request_failure_is_reported_not_masked_as_success(self):
        case = {"id": "G01", "question": "What is 2+2?",
                "expected_action": "answer_without_tool"}
        def fail(_payload):
            raise ConnectionError("Ollama not running")
        result = benchmark.evaluate_case(case, invoke=fail)
        self.assertEqual(result["status"], "LIVE_ERROR")
        self.assertFalse(result["route_correct"])
        self.assertIn("ConnectionError", result["diagnostic"])

    def test_fixture_check_finds_source_but_not_hidden_answer_key(self):
        """Unmocked search over a temporary repo containing its own evals/ dataset."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "evals").mkdir()
            (root / "evals" / "benchmark_v1.json").write_text(
                '{"text": "with urlopen(request, timeout=120)"}\n', encoding="utf-8"
            )
            (root / "model_client.py").write_text(
                "with urlopen(request, timeout=120) as response:\n", encoding="utf-8"
            )
            cases = [{"id": "SRC", "expected_action": "search_repository_code",
                      "target": {"path": "model_client.py", "text": "with urlopen(request"}}]
            with patch.dict(benchmark.repository_search.REPOSITORIES,
                            {"localcodepilot": root}, clear=True):
                checked = benchmark.check_fixtures(cases)
                matches = benchmark.repository_search.search_repository_code(
                    "with urlopen(request", repository="localcodepilot", limit=30
                )["matches"]
        self.assertEqual(checked[0][1], "PASS")
        self.assertEqual({m["path"] for m in matches}, {"model_client.py"})

    def test_fallback_retrieval_is_reported_separately_from_exact(self):
        case = {"id": "S01", "question": "Which file calls urlopen?",
                "expected_action": "search_repository_code",
                "target": {"path": "model_client.py", "text": "with urlopen(request"}}
        candidate = {"path": "model_client.py", "line": 37, "kind": "content",
                     "text": "with urlopen(request, timeout=120)",
                     "match_type": "keyword_fallback", "matched_terms": ["call", "urlopen"]}
        responses = iter([
            {"message": {"content": '{"action":"search_repository_code","query":"call_urlopen"}'}},
            {"message": {"content": "Found in model_client.py:37"}},
        ])
        agent = benchmark.structured_agent.existing_agent
        with patch.object(agent, "execute_approved_tool",
                          return_value=json.dumps({"matches": [], "truncated": False})), \
                patch.object(agent.repo, "search_repository_terms", return_value={
                    "terms": ["call", "urlopen"], "matches": [candidate],
                    "truncated": False, "scan_complete": True}):
            result = benchmark.evaluate_case(case, invoke=lambda payload: next(responses))
        self.assertEqual(result["retrieval"], "TARGET_RETRIEVED")
        self.assertEqual(result["search_mode"], "keyword_fallback")
        self.assertEqual(result["status"], "ANSWER_WITH_KEYWORD_CANDIDATES_NOT_FACT_CHECKED")

    def test_real_dataset_still_loads_after_evals_exclusion(self):
        # The dataset is read directly from disk, not through repository tools.
        self.assertEqual(benchmark.SUITE_FILE.parent.name, "evals")
        self.assertEqual(len(benchmark.load_cases()), 16)


if __name__ == "__main__":
    unittest.main()
