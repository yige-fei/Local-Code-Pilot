"""Offline Phase 3D tests; temporary test repositories are deleted afterward."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# This test file belongs in LocalCodePilot/tests/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from tools import repository_search as repo


class RepositorySearchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="localcodepilot_test_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "src").mkdir()
        (self.root / "src" / "client.py").write_text(
            "def ask_model():\n"
            "    return 'Ollama API call'\n"
            "\n"
            "class Client:\n"
            "    pass\n",
            encoding="utf-8",
        )
        (self.root / "README.md").write_text("Ollama demo\n", encoding="utf-8")
        (self.root / ".env").write_text("PASSWORD=hidden\n", encoding="utf-8")
        (self.root / "src" / "tokenizer.py").write_text(
            "def tokenize(): return 'tokens'\n", encoding="utf-8"
        )
        (self.root / "src" / "private_key.py").write_text(
            "secret = 'nope'\n", encoding="utf-8"
        )
        (self.root / "binary.py").write_bytes(b"\x00binary\x00")
        (self.root / ".venv").mkdir()
        (self.root / ".venv" / "ignored.py").write_text("Ollama\n")
        # Registry is changed only within this test process; the real registry is unchanged.
        registry = patch.dict(repo.REPOSITORIES, {"fixture": self.root}, clear=True)
        registry.start()
        self.addCleanup(registry.stop)

    def test_list_and_filters(self):
        result = repo.list_repository_files("fixture")
        self.assertIn("src/client.py", result["files"])
        self.assertIn("README.md", result["files"])
        self.assertIn("src/tokenizer.py", result["files"])
        self.assertNotIn(".env", result["files"])
        self.assertNotIn(".venv/ignored.py", result["files"])
        self.assertNotIn("src/private_key.py", result["files"])
        self.assertFalse(result["truncated"])

    def test_find_line_numbers(self):
        result = repo.search_repository_code("Ollama", "fixture")
        locations = {(m["path"], m["line"]) for m in result["matches"]}
        self.assertIn(("README.md", 1), locations)
        self.assertIn(("src/client.py", 2), locations)

    def test_retrieve_numbered_snippet(self):
        result = repo.read_repository_snippet("src/client.py", 1, 2, "fixture")
        self.assertEqual(result["lines"][0], {"line": 1, "text": "def ask_model():"})
        self.assertEqual(result["lines"][1]["line"], 2)

    def test_unknown_repo_blocked(self):
        with self.assertRaises(PermissionError):
            repo.list_repository_files("not-authorised")

    def test_directory_traversal_and_hidden_blocked(self):
        for path in ("../outside.py", "/etc/passwd", "src/../README.md", ".env", ".venv/ignored.py"):
            with self.subTest(path=path), self.assertRaises(PermissionError):
                repo.read_repository_snippet(path, 1, 1, "fixture")

    def test_symlinks_not_followed(self):
        with tempfile.TemporaryDirectory(prefix="localcodepilot_external_") as external:
            target = Path(external) / "external.py"
            target.write_text("Ollama external\n", encoding="utf-8")
            (self.root / "src" / "linked.py").symlink_to(target)
            (self.root / "linked_dir").symlink_to(Path(external), target_is_directory=True)
            listed = repo.list_repository_files("fixture")["files"]
            self.assertNotIn("src/linked.py", listed)
            self.assertNotIn("linked_dir/external.py", listed)
            self.assertEqual(repo.search_repository_code("external", "fixture")["matches"], [])
            with self.assertRaises(PermissionError):
                repo.read_repository_snippet("src/linked.py", 1, 1, "fixture")

    def test_bad_source_and_line_limits(self):
        for path in ("binary.py", "src/private_key.py"):
            with self.subTest(path=path), self.assertRaises(PermissionError):
                repo.read_repository_snippet(path, 1, 1, "fixture")
        with self.assertRaises(ValueError):
            repo.read_repository_snippet("src/client.py", 10, 12, "fixture")
        with self.assertRaises(ValueError):
            repo.search_repository_code("", "fixture")
        with self.assertRaises(ValueError):
            repo.list_repository_files("fixture", limit=0)

    def test_limit_reporting(self):
        result = repo.search_repository_code("Ollama", "fixture", limit=1)
        self.assertEqual(len(result["matches"]), 1)
        self.assertTrue(result["truncated"])
        result = repo.list_repository_files("fixture", limit=1)
        self.assertEqual(len(result["files"]), 1)
        self.assertTrue(result["truncated"])

    def test_top_level_evals_hidden_from_list_search_and_snippet(self):
        (self.root / "evals").mkdir()
        (self.root / "evals" / "benchmark_v1.json").write_text(
            '{"answer key": "Ollama API call"}\n', encoding="utf-8"
        )
        listed = repo.list_repository_files("fixture")["files"]
        self.assertFalse(any(p.startswith("evals/") for p in listed))
        self.assertIn("src/client.py", listed)

        paths = {m["path"] for m in repo.search_repository_code("Ollama", "fixture")["matches"]}
        self.assertFalse(any(p.startswith("evals/") for p in paths))
        self.assertIn("src/client.py", paths)
        # Neither content-only nor filename-only matches may reveal the directory.
        self.assertEqual(repo.search_repository_code("answer key", "fixture")["matches"], [])
        self.assertEqual(repo.search_repository_code("benchmark_v1", "fixture")["matches"], [])

        for path in ("evals/benchmark_v1.json", "EVALS/benchmark_v1.json", "Evals/benchmark_v1.json"):
            with self.subTest(path=path), self.assertRaises(PermissionError):
                repo.read_repository_snippet(path, 1, 1, "fixture")
        self.assertEqual(
            repo.read_repository_snippet("src/client.py", 1, 1, "fixture")["lines"][0]["text"],
            "def ask_model():",
        )

    def test_only_top_level_evals_is_excluded(self):
        (self.root / "src" / "evals").mkdir()
        (self.root / "src" / "evals" / "metrics.py").write_text(
            "def score():\n    return 'nested'\n", encoding="utf-8"
        )
        self.assertIn("src/evals/metrics.py", repo.list_repository_files("fixture")["files"])
        result = repo.read_repository_snippet("src/evals/metrics.py", 2, 2, "fixture")
        self.assertEqual(result["lines"][0]["text"], "    return 'nested'")

    # ---- Result ranking (matching itself remains a literal substring test) ----

    def _write(self, relative, text):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def _ranking_fixture(self):
        # Scan order is aaa/ -> tests/ -> zzz/, so the definition is found LAST.
        self._write("aaa/caller.py", "value = 1\nresult = run_widget()\n")
        self._write("tests/test_widget.py",
                    "".join(f"    assert run_widget() == {i}\n" for i in range(10)))
        self._write("zzz/widget.py", "\n\ndef run_widget():\n    return 1\n")

    def test_late_source_definition_outranks_earlier_test_references(self):
        self._ranking_fixture()
        result = repo.search_repository_code("run_widget", "fixture", limit=3)
        self.assertEqual(
            [(m["path"], m["line"]) for m in result["matches"]],
            [("zzz/widget.py", 3), ("aaa/caller.py", 2), ("tests/test_widget.py", 1)],
        )
        self.assertEqual(result["matches_found"], 12)
        self.assertTrue(result["truncated"])

    def test_indented_assignment_is_not_treated_as_definition(self):
        self._write("app/a_use.py", "def handler():\n    handle_request = build()\n")
        self._write("app/z_define.py", "handle_request = make_handler()\n")
        result = repo.search_repository_code("handle_request", "fixture")
        self.assertEqual([(m["path"], m["line"]) for m in result["matches"]],
                         [("app/z_define.py", 1), ("app/a_use.py", 2)])

    def test_definition_detection_requires_declared_name_to_contain_query(self):
        declares = [
            "def needle(x):", "    async def needle_async():", "class Needle:",
            "NEEDLE_LIMIT = 5", "needle: int = 3", "export function needle() {",
            "func (s *Server) Needle() {", "pub fn needle() {", "const needle = () => 1;",
        ]
        does_not = [
            "    needle = 1", "    match = needle()", "x = needle()", "needle == 1",
            "return needle", "# def needle", "def other(needle):", "needle()",
        ]
        for line in declares:
            with self.subTest(line=line):
                self.assertTrue(repo._defines(line, "needle"))
        for line in does_not:
            with self.subTest(line=line):
                self.assertFalse(repo._defines(line, "needle"))

    def test_test_code_remains_retrievable(self):
        self._write("tests/test_only.py", "def helper_fixture():\n    pass\n")
        only = repo.search_repository_code("helper_fixture", "fixture")
        self.assertEqual([m["path"] for m in only["matches"]], ["tests/test_only.py"])

        # Test references fill the slots left after implementation matches.
        self._write("tests/test_client.py", "from src.client import ask_model\n")
        mixed = repo.search_repository_code("ask_model", "fixture")
        self.assertEqual([m["path"] for m in mixed["matches"]],
                         ["src/client.py", "tests/test_client.py"])

        # A query that mentions tests is not ranked against test files.
        self._write("src/runner.py", "    run('test_case_alpha')\n")
        self._write("tests/test_cases.py", "def test_case_alpha():\n    pass\n")
        targeted = repo.search_repository_code("test_case", "fixture")
        self.assertEqual((targeted["matches"][0]["path"], targeted["matches"][0]["line"]),
                         ("tests/test_cases.py", 1))

    def test_exact_limit_is_not_truncated_and_skipped_files_prevent_complete_claim(self):
        result = repo.search_repository_code("ask_model", "fixture", limit=1)
        self.assertEqual(len(result["matches"]), 1)
        self.assertEqual(result["matches_found"], 1)
        self.assertFalse(result["truncated"])
        # binary.py was not readable, so exhaustive coverage is not claimed.
        self.assertEqual(result["files_skipped"], 1)
        self.assertFalse(result["scan_complete"])

        (self.root / "binary.py").unlink()
        clean = repo.search_repository_code("ask_model", "fixture", limit=1)
        self.assertFalse(clean["truncated"])
        self.assertTrue(clean["scan_complete"])

    def test_resource_bounds_report_truncated_not_complete(self):
        for bound, value in (("MAX_FILES_CONSIDERED", 1), ("MAX_TOTAL_READ_BYTES", 5)):
            with self.subTest(bound=bound), patch.object(repo, bound, value):
                result = repo.search_repository_code("ask_model", "fixture", limit=5)
                # Zero matches here must not read as "absent from the repository".
                self.assertEqual(result["matches"], [])
                self.assertTrue(result["truncated"])
                self.assertFalse(result["scan_complete"])

    def test_ranked_results_are_deterministic_and_consistent_across_limits(self):
        self._ranking_fixture()
        runs = [repo.search_repository_code("run_widget", "fixture", limit=8) for _ in range(3)]
        self.assertEqual(runs[0], runs[1])
        self.assertEqual(runs[1], runs[2])
        shorter = repo.search_repository_code("run_widget", "fixture", limit=2)
        self.assertEqual(shorter["matches"], runs[0]["matches"][:2])

    def test_ranking_cannot_promote_excluded_or_linked_sources(self):
        self._write("evals/answer_key.py", "def secret_target():\n")
        self._write(".hidden/defs.py", "def secret_target():\n")
        self._write("src/credentials.py", "def secret_target():\n")
        self._write("tests/test_use.py", "    secret_target()\n")
        with tempfile.TemporaryDirectory(prefix="localcodepilot_external_") as external:
            (Path(external) / "defs.py").write_text("def secret_target():\n", encoding="utf-8")
            (self.root / "linked").symlink_to(Path(external), target_is_directory=True)
            result = repo.search_repository_code("secret_target", "fixture")
        self.assertEqual([m["path"] for m in result["matches"]], ["tests/test_use.py"])

    # ---- Keyword fallback (only used after an exact search finds nothing) ----

    # Vocabulary deliberately unrelated to this project's own code or benchmark,
    # because the real repository (including these tests) is searched by itself.
    QUESTION = "Find the function that registers enabled widget plugins."
    INVENTED = "register_enabled_widget_plugin_hooks"

    def _fallback_fixture(self):
        self._write("aaa/notes.py", "# widget notes\nregistered = 1\n")  # one term per line
        self._write("aaa/usage.py", "    register_widget()\n")
        self._write("zzz/registry.py", "\n\ndef register_widget():\n    pass\n")

    def test_fallback_prefers_distinctive_terms_and_code_over_prose(self):
        # Generic words (send/request/local/model) fill many lines, including an inbound
        # handler signature; the distinctive pair (empty, prompt) appears once, in code.
        self._write("web/handlers.py", "".join(
            f"async def send_reply_{i}(request):\n    return send(request, local_model)\n" for i in range(12)))
        self._write("llm/client.py", (
            '"""Sends requests to the local model; an empty prompt is rejected."""\n'
            "def ask(prompt):\n    if not prompt.strip():\n"
            '        raise ValueError("Prompt cannot be empty.")\n    return send_request(prompt)\n'))
        self._write("docs/guide.md", "Send requests to the local model; an empty prompt is an error.\n")
        question = ("Find the Python function responsible for sending requests to the local model. "
                    "Identify its filename and explain how it handles an empty prompt.")
        result = repo.search_repository_terms(question, "model_request", "fixture")
        for scaffolding in ("python", "respon", "identi", "filena"):
            self.assertNotIn(scaffolding, result["terms"])
        self.assertIn("empty", result["terms"])
        self.assertIn("prompt", result["terms"])
        top = [(m["path"], m["line"]) for m in result["matches"]]
        self.assertEqual(top[0], ("llm/client.py", 4))  # raise ValueError("Prompt cannot be empty.")
        # Code is asked for: the docstring and the guide come after every code line.
        prose = [top.index(p) for p in (("llm/client.py", 1), ("docs/guide.md", 1)) if p in top]
        code = [i for i, p in enumerate(top) if p not in (("llm/client.py", 1), ("docs/guide.md", 1))]
        self.assertTrue(all(i > max(code) for i in prose), top)
        # Without a request for code, prose is ranked by its terms like any other line.
        prose_q = repo.search_repository_terms(
            "Which guide says sending requests to the local model with an empty prompt fails?", "", "fixture")
        self.assertEqual(prose_q["matches"][0]["path"], "docs/guide.md")

    def test_fallback_terms_split_identifiers_and_drop_question_words(self):
        terms, files = repo.fallback_terms(
            "Where does the billing service validate refund amounts in billing_client.py?",
            "validateRefundAmounts")
        self.assertEqual(terms, ["bill", "servic", "valida", "refund", "amount"])
        self.assertEqual(files, ["billing_client.py"])
        # A stem containing another stem is redundant ("parse" given "pars").
        self.assertEqual(repo.fallback_terms("parses", "parse_json")[0], ["pars", "json"])
        self.assertEqual(len(repo.fallback_terms(" ".join(f"word{c}x" for c in "abcdefghijklmnop"))[0]),
                         repo.FALLBACK_MAX_TERMS)
        self.assertEqual(repo.fallback_terms("Where is the code defined in this file?"), ([], []))

    def test_exact_search_misses_invented_identifier_but_fallback_recovers(self):
        self._fallback_fixture()
        self.assertEqual(repo.search_repository_code(self.INVENTED, "fixture")["matches"], [])
        result = repo.search_repository_terms(self.QUESTION, self.INVENTED, "fixture")
        self.assertEqual(result["search_mode"], "keyword_fallback")
        located = [(m["path"], m["line"]) for m in result["matches"]]
        # The late declaration outranks the earlier call; one-term lines are excluded.
        self.assertEqual(located, [("zzz/registry.py", 3), ("aaa/usage.py", 1)])
        for match in result["matches"]:
            self.assertEqual(match["match_type"], "keyword_fallback")
            self.assertGreaterEqual(len(match["matched_terms"]), 2)

    def test_fallback_returns_nothing_for_unrelated_or_single_term_questions(self):
        self._fallback_fixture()
        unrelated = repo.search_repository_terms(
            "How is the quantum flux capacitor calibrated?", "flux_capacitor", "fixture")
        self.assertEqual(unrelated["matches"], [])
        self.assertFalse(unrelated["scan_complete"])  # binary.py was unreadable
        single = repo.search_repository_terms("Where is tokenizer?", "tokenizer", "fixture")
        self.assertEqual(single["terms"], ["tokeni"])
        self.assertEqual((single["matches"], single["files_considered"]), ([], 0))
        with self.assertRaises(PermissionError):
            repo.search_repository_terms(self.QUESTION, "", "not-authorised")
        for bad in (("x" * 2001, ""), (self.QUESTION, "q" * 121), ("a\x00b", ""), (None, "")):
            with self.subTest(bad=str(bad)[:20]), self.assertRaises(ValueError):
                repo.search_repository_terms(*bad, repository="fixture")

    def test_fallback_cannot_reach_excluded_hidden_sensitive_or_linked_files(self):
        line = "def register_widget(): pass\n"
        for relative in ("evals/answer_key.py", ".hidden/defs.py", "src/credentials.py",
                         "node_modules/pkg.py"):
            self._write(relative, line)
        with tempfile.TemporaryDirectory(prefix="localcodepilot_external_") as external:
            (Path(external) / "defs.py").write_text(line, encoding="utf-8")
            (self.root / "linked").symlink_to(Path(external), target_is_directory=True)
            result = repo.search_repository_terms(self.QUESTION, self.INVENTED, "fixture")
        self.assertEqual(result["matches"], [])

    def test_fallback_ranking_is_deterministic_and_prefers_more_terms_then_named_file(self):
        self._write("aaa/two.py", "refund_amount = 1\n")  # 2 terms, a declaration
        self._write("bbb/tests/test_four.py", "    validate_refund_amount_limits()\n")
        self._write("ccc/two_named.py", "    refund_amount = 1\n")
        self._write("zzz/three.py", "    run(validate, refund, amount)\n")
        question = "Where are refund amount limits validated in two_named.py?"
        runs = [repo.search_repository_terms(question, "", "fixture") for _ in range(3)]
        self.assertEqual(runs[0], runs[1])
        self.assertEqual(runs[1], runs[2])
        self.assertEqual([m["path"] for m in runs[0]["matches"]], [
            "zzz/three.py",              # 3 terms, found last
            "ccc/two_named.py",          # 2 terms, in the file the question names
            "aaa/two.py",                # 2 terms, a declaration
            "bbb/tests/test_four.py",    # 4 terms, but test code ranks after implementation
        ])
        shorter = repo.search_repository_terms(question, "", "fixture", limit=2)
        self.assertEqual(shorter["matches"], runs[0]["matches"][:2])
        self.assertTrue(shorter["truncated"])
        self.assertEqual(shorter["matches_found"], 4)

    def test_fallback_respects_resource_bounds(self):
        self._fallback_fixture()
        for bound, value in (("MAX_FILES_CONSIDERED", 1), ("MAX_TOTAL_READ_BYTES", 5)):
            with self.subTest(bound=bound), patch.object(repo, bound, value):
                result = repo.search_repository_terms(self.QUESTION, self.INVENTED, "fixture")
                self.assertLessEqual(result["files_considered"], max(value, 1))
                self.assertTrue(result["truncated"])
                self.assertFalse(result["scan_complete"])


if __name__ == "__main__":
    unittest.main()
