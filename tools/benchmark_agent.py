"""Phase 4B: read-only evaluation of LocalCodePilot's existing structured agent.

Offline checks verify the fixed evaluation targets are still present in the
approved repository. Live evaluation is opt-in: it calls local Ollama, runs the
existing bounded search path, and prints separate routing/retrieval/answer data.
No project files are created or modified by this module.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

if __package__:
    from . import structured_agent
    from . import repository_search
else:
    import structured_agent
    import repository_search

SUITE_FILE = Path(__file__).resolve().parents[1] / "evals" / "benchmark_v1.json"
EXPECTED_ACTIONS = frozenset({"search_repository_code", "answer_without_tool"})
MAX_CASES = 40
MAX_SUITE_BYTES = 48_000


def load_cases(path: Path = SUITE_FILE) -> list[dict[str, Any]]:
    """Validate the fixed test dataset before running any model requests."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_SUITE_BYTES:
        raise ValueError("Benchmark file missing, symlinked, or too large")
    data = json.loads(path.read_text(encoding="utf-8"))
    if type(data) is not dict or data.get("version") != 1 or type(data.get("cases")) is not list:
        raise ValueError("Invalid benchmark dataset version or shape")
    cases = data["cases"]
    if not 1 <= len(cases) <= MAX_CASES:
        raise ValueError("Invalid number of benchmark cases")
    seen = set()
    for case in cases:
        if type(case) is not dict or set(case) not in (
            {"id", "question", "expected_action"},
            {"id", "question", "expected_action", "target"},
        ):
            raise ValueError("Invalid benchmark case fields")
        case_id, question, action = (case[k] for k in ("id", "question", "expected_action"))
        if (type(case_id) is not str or not 1 <= len(case_id) <= 24 or case_id in seen
                or type(question) is not str or not question.strip()
                or len(question) > structured_agent.MAX_QUESTION_CHARS
                or action not in EXPECTED_ACTIONS):
            raise ValueError("Invalid or duplicate benchmark case")
        seen.add(case_id)
        if action == "search_repository_code":
            target = case.get("target")
            if (type(target) is not dict or set(target) != {"path", "text"}
                    or type(target["path"]) is not str
                    or type(target["text"]) is not str
                    or not target["text"] or len(target["text"]) > 200):
                raise ValueError("Repository case requires a bounded target")
            # This validates path syntax, not the file contents, and never opens it.
            repository_search._relative_parts(target["path"])
        elif "target" in case:
            raise ValueError("General question must not contain a repository target")
    return cases


def target_in_matches(case: dict[str, Any], matches: list[dict[str, Any]]) -> bool:
    target = case.get("target")
    if target is None:
        return False
    return any(
        type(item) is dict
        and item.get("path") == target["path"]
        and item.get("kind") == "content"
        and type(item.get("text")) is str
        and target["text"] in item["text"]
        for item in matches
    )


def check_fixtures(cases: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    """Check target text using the *existing authorised search API*.

    A truncated search that omits the target is INCONCLUSIVE, never a fabricated
    pass. This checks fixture freshness, not Qwen or answer correctness.
    """
    results = []
    for case in cases:
        if case["expected_action"] == "answer_without_tool":
            results.append((case["id"], "N/A", "No source expected"))
            continue
        target = case["target"]
        try:
            result = repository_search.search_repository_code(
                target["text"], repository="localcodepilot", limit=30
            )
            found = target_in_matches(case, result["matches"])
            status = "PASS" if found else ("INCONCLUSIVE" if result["truncated"] else "MISSING")
            detail = f"{target['path']} | truncated={result['truncated']}"
        except (ValueError, OSError, PermissionError) as exc:
            status, detail = "ERROR", f"{type(exc).__name__}: {exc}"
        results.append((case["id"], status, detail))
    return results


def sample_metrics(result: dict[str, Any], phase: str, elapsed_s: float) -> dict[str, Any]:
    """Read-only capture of Ollama's available response metadata."""
    return {
        "phase": phase,
        "wall_seconds": round(elapsed_s, 2),
        "done_reason": result.get("done_reason"),
        "prompt_tokens": result.get("prompt_eval_count"),
        "generated_tokens": result.get("eval_count"),
        "load_seconds": round(result["load_duration"] / 1e9, 2)
            if type(result.get("load_duration")) in (float, int) else None,
        "ollama_seconds": round(result["total_duration"] / 1e9, 2)
            if type(result.get("total_duration")) in (float, int) else None,
    }


def evaluate_case(case: dict[str, Any], invoke=None) -> dict[str, Any]:
    """Run a single case; no automatic semantic scoring or retries."""
    invoke = invoke or structured_agent.local_ollama_invoke
    metrics = []

    def measured(payload: dict[str, Any]) -> dict[str, Any]:
        phase = "routing" if "format" in payload else "answer"
        start = time.perf_counter()
        result = invoke(payload)
        if not isinstance(result, dict):
            raise ValueError("Ollama returned a non-object")
        metrics.append(sample_metrics(result, phase, time.perf_counter() - start))
        return result

    started = time.perf_counter()
    try:
        outcome = structured_agent.run_session(
            case["question"], measured,
            require_source=(case["expected_action"] == "search_repository_code"),
        )
    except Exception as exc:
        return {
            "id": case["id"], "status": "LIVE_ERROR", "route_correct": False,
            "retrieval": "NOT_EXECUTED", "answer": "",
            "diagnostic": f"{type(exc).__name__}: {exc}",
            "metrics": metrics, "wall_seconds": round(time.perf_counter() - started, 2),
        }

    proposed = outcome.proposal or {}
    route_correct = proposed.get("action") == case["expected_action"]
    evidence = outcome.evidence
    if case["expected_action"] == "answer_without_tool":
        retrieval = "N/A"
    elif evidence is None:
        retrieval = "NOT_EXECUTED"
    elif target_in_matches(case, evidence.get("matches", [])):
        retrieval = "TARGET_RETRIEVED"
    else:
        retrieval = "TARGET_NOT_IN_RESULTS_TRUNCATED" if evidence.get("truncated") else "TARGET_NOT_RETRIEVED"

    return {
        "id": case["id"],
        "status": outcome.status,
        "route_correct": route_correct,
        "retrieval": retrieval,
        "search_truncated": evidence.get("truncated") if evidence is not None else None,
        # "keyword_fallback" when the exact search found nothing and candidates were used.
        "search_mode": evidence.get("search_mode", "exact") if evidence is not None else None,
        "proposal": proposed,
        "answer": outcome.answer,
        "diagnostic": outcome.detail,
        "metrics": metrics,
        "wall_seconds": round(time.perf_counter() - started, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument("--check-fixtures", action="store_true", help="Offline, never invokes Ollama")
    commands.add_argument("--live", action="store_true", help="Run selected questions against local Ollama")
    parser.add_argument("--limit", type=int, default=3, help="Number of cases for a live run, default 3")
    args = parser.parse_args()

    cases = load_cases()
    if args.check_fixtures:
        checked = check_fixtures(cases)
        for case_id, status, detail in checked:
            print(f"{case_id}: {status} — {detail}")
        ok = sum(status == "PASS" for _, status, _ in checked)
        source_count = sum(c["expected_action"] == "search_repository_code" for c in cases)
        print(f"\nSource targets present: {ok}/{source_count}; no model requests made.")
        if ok != source_count:
            raise SystemExit(2)
        return

    if not 1 <= args.limit <= len(cases):
        parser.error(f"--limit must be 1–{len(cases)}")
    print(f"Running {args.limit} local evaluation cases; no benchmark output files written.")
    results = []
    for case in cases[:args.limit]:
        result = evaluate_case(case)
        results.append(result)
        print("\n===", result["id"], "===")
        print("QUESTION:", case["question"])
        print("STATUS:", result["status"])
        print("ROUTE CORRECT:", result["route_correct"])
        print("RETRIEVAL:", result["retrieval"])
        print("SEARCH TRUNCATED:", result.get("search_truncated"))
        print("SEARCH MODE:", result.get("search_mode"))
        print("PROPOSAL:", json.dumps(result.get("proposal"), ensure_ascii=True))
        print("ANSWER (HUMAN REVIEW REQUIRED):", result["answer"][:1000])
        if result["diagnostic"]:
            print("DETAIL:", result["diagnostic"])
        print("METRICS:", json.dumps(result["metrics"], ensure_ascii=True))
        print("WALL SECONDS:", result["wall_seconds"])
    print("\n=== SUMMARY (not a semantic accuracy score) ===")
    print("Route correct:", sum(r["route_correct"] for r in results), "/", len(results))
    source_results = [r for r, c in zip(results, cases) if c["expected_action"] == "search_repository_code"]
    print("Expected source retrieved:", sum(r["retrieval"] == "TARGET_RETRIEVED" for r in source_results), "/", len(source_results))
    print("  of which via keyword fallback:", sum(r["retrieval"] == "TARGET_RETRIEVED"
          and r.get("search_mode") == "keyword_fallback" for r in source_results))
    print("Final answers: HUMAN REVIEW REQUIRED; no claim of factual accuracy.")


if __name__ == "__main__":
    main()
