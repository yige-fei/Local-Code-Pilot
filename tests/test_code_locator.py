"""Source-first code discovery on an independent synthetic repository (no model)."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import chat_service as chat
from tools import code_locator as locator
from tools import repository_search as repo

LONG_BODY = "".join(f"    step_{n} = entries[{n}] if len(entries) > {n} else None\n" for n in range(40))
FILES = {
    "billing/invoices.py": (
        '"""Invoice records for the accounting service."""\nimport sqlite3\n\n\n'
        "class InvoiceStore:\n"
        "    def __init__(self, path):\n        self.db = sqlite3.connect(path)\n\n"
        "    def persist_invoice(self, invoice):\n"
        "        self.db.execute('INSERT INTO invoices VALUES (?)', (invoice,))\n"
        "        self.db.commit()\n\n"
        "    def load_invoice(\n        self,\n        number,\n    ):\n"
        "        row = self.db.execute('SELECT body FROM invoices WHERE number = ?', (number,)).fetchone()\n"
        "        return row[0] if row else None\n"),
    "uploads/guards.py": (
        "import re\n\nBLOCKED_SUFFIXES = ('.exe', '.bat')\n"
        "_QUOTES = re.compile(r'\"\"\"')  # an odd number of triple quotes on one line\n\n\n"
        "def deny_unsafe_upload(filename):\n"
        '    """Refuse executable uploads."""\n'
        "    if filename.lower().endswith(BLOCKED_SUFFIXES):\n"
        "        raise PermissionError('executable uploads are refused')\n"
        "    return filename\n\n\n"
        "def summarise_entries(entries):\n" + LONG_BODY
        + "    checksum = audit_trail_checksum(entries)\n    return checksum\n"),
    "web/src/cart.ts": (
        "export interface Item { price: number; quantity: number }\n\n"
        "export function computeCartTotal(items: Item[]): number {\n"
        "  let total = 0;\n  for (const item of items) {\n    total += item.price * item.quantity;\n  }\n"
        "  return total;\n}\n\n"
        "export const applyDiscount = (total: number, percent: number): number => {\n"
        "  return total * (1 - percent / 100);\n};\n"),
    "tests/test_guards.py": "def test_refuse_executable_upload():\n    assert executable_upload_refused()\n",
    "README.md": "Executable uploads are refused and invoices are saved.\n",
    # Never searchable: sensitive names, the excluded evals/ tree, and a symlink.
    ".env": "UPLOAD_SECRET=refuse executable uploads\n",
    "secrets.py": "def refuse_executable_uploads_secret():\n    return 'executable uploads refused'\n",
    "evals/answers.py": "def refuse_executable_uploads_answer():\n    return 'executable uploads refused'\n",
}
FORBIDDEN = (".env", "secrets.py", "evals/", "uploads/linked.py", "outside")


class NoModel:
    def __call__(self, payload):
        raise AssertionError("source-first search must not call a model")


class LocatorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="localcodepilot_locate_")
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        self.root = base / "repo"
        for relative, text in FILES.items():
            (self.root / relative).parent.mkdir(parents=True, exist_ok=True)
            (self.root / relative).write_text(text, encoding="utf-8")
        (base / "outside.py").write_text("def refuse_executable_upload_link():\n    return 'executable uploads'\n",
                                         encoding="utf-8")
        os.symlink(base / "outside.py", self.root / "uploads" / "linked.py")
        patched = patch.dict(repo.REPOSITORIES, {"localcodepilot": self.root}, clear=True)
        patched.start()
        self.addCleanup(patched.stop)

    def ask(self, question):
        return chat.search_reply(question, invoke=NoModel())

    def assert_labels_are_the_real_lines(self, report):
        for excerpt in report["context"]:
            lines = (self.root / excerpt["path"]).read_text(encoding="utf-8").splitlines()
            for row in excerpt["text"].splitlines():
                if row == "…":
                    continue
                number, _, text = row.partition("| ")
                self.assertEqual(text, lines[int(number) - 1], f"{excerpt['path']}:{number}")
        for row in report["answer"].splitlines():  # the same labels in the Markdown shown to the user
            number, bar, text = row.partition(" | ")
            if bar and number.strip().isdigit():
                self.assertTrue(any(text == line for e in report["context"]
                                    for line in (self.root / e["path"]).read_text().splitlines()))

    def test_routing_location_questions_are_source_first_and_explanations_use_the_model(self):
        self.assertFalse(locator.wants_explanation("Where are executable uploads refused?"))
        self.assertFalse(locator.wants_explanation("Which function adds up the cart total?"))
        for question in ("Explain how invoices are saved.", "How does load_invoice work?",
                         "Why are uploads refused?", "What does persist_invoice do?"):
            self.assertTrue(locator.wants_explanation(question), question)
        with patch.object(chat, "codebase_reply", return_value={"status": "X"}) as explained:
            self.assertEqual(chat.search_reply("How does load_invoice work?")["status"], "X")
        explained.assert_called_once()

    def test_a_described_behaviour_finds_the_implementing_function_and_its_real_source(self):
        report = self.ask("Where are executable uploads blocked?")  # code says 'refuse', not 'block'
        self.assertEqual((report["status"], report["level"], report["model_calls"]),
                         (locator.LOCATED, "info", 0))
        top = report["matches"][0]
        self.assertEqual((top["path"], top["line"], top["end_line"], top["name"]),
                         ("uploads/guards.py", 7, 11, "deny_unsafe_upload"))
        self.assertEqual((report["context"][0]["start_line"], report["context"][0]["end_line"]), (7, 11))
        self.assertIn("`deny_unsafe_upload` · `uploads/guards.py` lines 7–11", report["answer"])
        self.assertIn(" 9 |     if filename.lower().endswith(BLOCKED_SUFFIXES):", report["answer"])
        self.assertIn("No model wrote this answer", report["answer"])
        definitions = [m["path"] for m in report["matches"] if m["basis"] == "definition"]
        self.assertEqual(definitions[-1], "tests/test_guards.py")  # tests rank after implementation
        self.assert_labels_are_the_real_lines(report)

    def test_typescript_definitions_and_methods_are_located_with_their_ranges(self):
        report = self.ask("Which function adds up the price of the cart items?")
        top = report["matches"][0]
        self.assertEqual((top["path"], top["name"], top["line"], top["end_line"]),
                         ("web/src/cart.ts", "computeCartTotal", 3, 9))  # the closing brace included
        self.assert_labels_are_the_real_lines(report)
        report = self.ask("Which method saves an invoice?")
        self.assertEqual((report["matches"][0]["name"], report["matches"][0]["line"]),
                         ("InvoiceStore.persist_invoice", 9))
        spans = [(c["path"], c["start_line"], c["end_line"]) for c in report["context"]]
        for i, (path, start, end) in enumerate(spans):  # a class excerpt never repeats a shown method
            self.assertFalse(any(p == path and s <= end and start <= e for p, s, e in spans[:i]), spans)

    def test_multi_part_questions_show_source_for_each_part(self):
        report = self.ask("Where is an invoice saved? Where is an invoice loaded?")
        shown = {(c["path"], c["anchor_line"]) for c in report["context"]}
        self.assertIn(("billing/invoices.py", 9), shown)    # persist_invoice
        self.assertIn(("billing/invoices.py", 13), shown)   # load_invoice, multi-line signature
        load = next(c for c in report["context"] if c["anchor_line"] == 13)
        self.assertEqual(load["end_line"], 18)
        self.assertIn("*For:* “Where is an invoice saved?”", report["answer"])
        self.assertIn("*For:* “Where is an invoice loaded?”", report["answer"])
        self.assert_labels_are_the_real_lines(report)

    def test_long_definitions_are_cut_visibly_within_the_line_bound(self):
        report = self.ask("Where is the audit trail checksum computed?")
        excerpt = next(c for c in report["context"] if c["anchor_line"] == 14)
        rows = [r for r in excerpt["text"].splitlines() if r != "…"]
        self.assertLessEqual(len(rows), locator.EXCERPT_LINES)
        self.assertTrue(rows[0].startswith("14| def summarise_entries"))  # the definition line, then a gap
        self.assertIn("55|     checksum = audit_trail_checksum(entries)", excerpt["text"])
        self.assertIn("*Not shown: lines 15–", report["answer"])
        self.assert_labels_are_the_real_lines(report)

    def test_a_written_name_uses_one_literal_search_and_finds_the_whole_definition(self):
        with patch.object(locator.agent.existing_agent, "execute_approved_tool",
                          wraps=locator.agent.existing_agent.execute_approved_tool) as dispatcher, \
                patch.object(repo, "search_question_parts") as scan:
            report = self.ask("Where is `load_invoice` defined?")
        self.assertEqual(dispatcher.call_count, 1)
        scan.assert_not_called()
        self.assertEqual((report["context"][0]["start_line"], report["context"][0]["end_line"]), (13, 18))
        self.assertIn("`load_invoice` · `billing/invoices.py` lines 13–18", report["answer"])
        self.assertIn("exact text", report["answer"])

    def test_no_match_is_reported_without_an_answer_or_a_guess(self):
        report = self.ask("Where is the payment checkout implemented?")
        self.assertEqual((report["status"], report["level"], report["answer"]), ("NO_MATCHES", "warning", ""))
        self.assertIn("paymen", report["detail"])
        self.assertEqual((report["matches"], report["context"]), ([], []))

    def test_excluded_sensitive_and_symlinked_files_never_appear(self):
        report = self.ask("Where are executable uploads refused? Which secret refuses uploads?")
        text = repr(report)
        for forbidden in FORBIDDEN:
            self.assertNotIn(forbidden, text.replace(str(self.root), ""), forbidden)

    def test_reads_scans_and_answer_size_stay_bounded(self):
        with patch.object(repo, "read_repository_snippet", wraps=repo.read_repository_snippet) as reads, \
                patch.object(repo, "search_question_parts", wraps=repo.search_question_parts) as scans:
            result = locator.locate("Where is an invoice saved? Where is an invoice loaded? "
                                    "Where are executable uploads refused?")
        self.assertLessEqual(reads.call_count, locator.MAX_READS + 1)  # + one end-of-file clip
        self.assertLessEqual(result.reads, locator.MAX_READS)  # a two-read excerpt never overruns
        self.assertEqual(scans.call_count, 1)
        self.assertLessEqual(len(result.excerpts), locator.MAX_EXCERPTS)
        self.assertLessEqual(len(result.answer), locator.MAX_ANSWER_CHARS)
        self.assertEqual(result.dispatcher_calls, 0)

    def test_explicit_documentation_searches_return_documentation_as_answers(self):
        report = self.ask("Where in the README are executable uploads refused?")
        top = report["matches"][0]
        self.assertEqual((top["path"], top["mention"], report["status"]), ("README.md", False, locator.LOCATED))
        plain = self.ask("Where are executable uploads blocked?")   # not asked for: still a mention
        readme = next(m for m in plain["matches"] if m["path"] == "README.md")
        self.assertTrue(readme["mention"])

    def test_source_cannot_break_out_of_its_code_fence(self):
        fenced = locator._fence("a.py", [(1, "x = '```'"), (2, "```")])
        self.assertEqual(fenced.count("```"), 2)  # only the opening and closing fence


NOTES = {
    "notes/archive.py": (
        '"""Note archive for the notebook service."""\n\n\n'
        "class NoteArchive:\n"
        "    def __init__(self, path):\n"
        "        if not path:\n"
        "            raise ValueError('Notes must be saved to a real archive file.')\n"   # words in a message
        "        self.store_path = path\n"                                            # set-up, not the operation
        "        self.rows = []\n\n"
        "    def append_note(self, note):\n"
        "        self.rows.append(note)\n"
        "        self.write_rows()\n\n"
        "    def write_rows(self):\n"
        "        with open(self.store_path, 'w') as handle:\n"
        "            handle.write('\\n'.join(self.rows))\n"),
    "notes/history.py": (
        "def recent_history(history, count):\n"   # 'history' contains 'stor' but saves nothing
        "    return history[-count:]\n"),
    "web/client.ts": (
        "export async function shareNote(text: string, mode: string) {\n"
        "  if (mode === \"draft\") return null;\n"
        "  // The archive keeps drafts for the notebook\n"
        "  return fetch(\"/api/share\", { method: \"POST\", body: text });\n"
        "}\n"),
    "tests/test_archive.py": (
        "def test_archive_rejects_empty_path():\n"
        "    ask('Where is the refund ledger reconciled?')\n"   # the question only as test input
        "    assert NoteArchive\n"
        "    invoice_rows = ['first']\n"),   # 'invoice' occurs only in this test
    "notes/errors.py": (
        "def report_problem(log):\n"
        "    log.warning('the refund ledger could not be reconciled')\n"),   # words only in a message
    "shop/cart.py": (
        "class ShoppingCart:\n"
        "    def total(self):\n"
        "        return sum(self.prices)\n"),
}


class PrecisionTests(unittest.TestCase):
    """Executable code beats incidental text; mentions are labelled, never presented as implementations."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="localcodepilot_precision_")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for relative, text in NOTES.items():
            (self.root / relative).parent.mkdir(parents=True, exist_ok=True)
            (self.root / relative).write_text(text, encoding="utf-8")
        patched = patch.dict(repo.REPOSITORIES, {"localcodepilot": self.root}, clear=True)
        patched.start()
        self.addCleanup(patched.stop)

    def ask(self, question):
        return chat.search_reply(question, invoke=NoModel())

    def test_the_operation_outranks_set_up_and_messages_that_use_the_same_words(self):
        report = self.ask("Where are notes saved to the archive?")
        names = [m.get("name") for m in report["matches"]]
        self.assertIn(names[0], ("NoteArchive.write_rows", "NoteArchive.append_note"))
        self.assertLess(max(names.index("NoteArchive.write_rows"), names.index("NoteArchive.append_note")),
                        names.index("NoteArchive.__init__"))  # constructor: set-up, ranked after operations
        self.assertNotIn("recent_history", names)  # 'history' is not 'store': matches start a word part
        self.assertEqual(report["status"], locator.LOCATED)

    def test_only_mentions_in_tests_and_messages_report_no_confident_implementation(self):
        report = self.ask("Where is the refund ledger reconciled?")
        self.assertEqual((report["status"], report["level"], report["model_calls"]),
                         (locator.NO_CONFIDENT, "warning", 0))
        self.assertTrue(report["answer"].startswith("**No confident implementation identified.**"))
        self.assertTrue(report["matches"] and all(m["mention"] for m in report["matches"]))
        by_path = {m["path"]: m for m in report["matches"]}
        self.assertEqual(by_path["notes/errors.py"]["evidence"], "text")   # a log message
        self.assertTrue(by_path["tests/test_archive.py"]["test"])          # a test's input text
        self.assertIn("A mention, not an implementation", report["answer"])
        self.assertEqual(chat.STATUS_TEXT[locator.NO_CONFIDENT][0], "warning")

    def test_explicit_test_searches_still_return_tests_as_answers(self):
        report = self.ask("Which test checks that the archive rejects an empty path?")
        top = report["matches"][0]
        self.assertEqual((top["path"], top["mention"], report["status"]),
                         ("tests/test_archive.py", False, locator.LOCATED))

    def test_compared_values_are_code_and_sentences_and_comments_are_text(self):
        self.assertIn("draft", repo.code_part('if (mode === "draft") return null;', False))
        self.assertNotIn("archive", repo.code_part("raise ValueError('saved to a real archive')  # x", True))
        self.assertNotIn("keeps", repo.code_part("x = 1  # the archive keeps it", True))
        self.assertEqual(repo.word_parts("HTTPRequest shareNote"), "http request share note")
        report = self.ask("Where does the client share a draft note?")
        top = report["matches"][0]
        self.assertEqual((top["name"], top["evidence"]), ("shareNote", "code"))


    def test_a_word_found_nowhere_is_missing_evidence_not_proof_of_absence(self):
        report = self.ask("Which code makes sure notes are written to the archive file?")   # 'sure': filler
        self.assertEqual(report["status"], locator.NO_CONFIDENT)
        self.assertTrue(report["answer"].startswith("**No confident implementation identified.**"))
        self.assertIn("sure occur nowhere in the searched files", report["answer"])
        self.assertIn("not proof that this behaviour is absent", report["answer"])
        self.assertNotIn("No implementation was found", report["answer"])
        top = [m["name"] for m in report["matches"][:2]]   # the ranking is unchanged: the operation is shown
        self.assertEqual(set(top), {"NoteArchive.append_note", "NoteArchive.write_rows"})
        self.assertFalse(report["matches"][0]["mention"])
        self.assertIn("**Not confirmed as the implementation:**", report["answer"])
        nothing = self.ask("Where is the payment gateway configured?")   # no word occurs at all
        self.assertEqual(nothing["status"], locator.NO_MATCHES)
        self.assertIn("not that the behaviour is absent", nothing["detail"])

    def test_a_word_found_only_in_tests_makes_matching_application_code_unconfirmed(self):
        report = self.ask("Where are invoices appended to the archive?")   # 'invoice' only in a test
        self.assertEqual(report["status"], locator.NO_CONFIDENT)
        self.assertIn("invoic occurs only in tests", report["answer"])
        top = report["matches"][0]
        self.assertEqual((top["name"], top["mention"], top["unsupported_terms"]),
                         ("NoteArchive.append_note", False, ["invoic"]))
        test_rows = [m for m in report["matches"] if m["path"] == "tests/test_archive.py"]
        self.assertTrue(test_rows and all(m["mention"] for m in test_rows))
        asked = self.ask("Which test uses the invoice rows for the archive?")   # tests asked for: an answer
        self.assertEqual((asked["status"], asked["matches"][0]["path"], asked["matches"][0]["mention"]),
                         (locator.LOCATED, "tests/test_archive.py", False))

    def test_a_method_inherits_its_class_name_as_scope_evidence_and_names_count_once(self):
        report = self.ask("Where is the shopping cart total computed?")
        top = report["matches"][0]
        self.assertEqual(top["name"], "ShoppingCart.total")
        self.assertIn("shopp", top["file_terms"])   # only in the enclosing class's name
        self.assertEqual(top["name_terms"], ["total"])


IDENTIFIERS = {
    "web/NoteRow.tsx": "export function NoteRow({ title }: { title: string }) {\n  return <li>{title}</li>;\n}\n",
    "web/legacy/NoteRow.jsx": "export const NoteRow = (props) => null;\n",
    "web/NoteList.tsx": ("import { NoteRow } from './NoteRow';\n\n"
                         "export function NoteList({ notes }: { notes: string[] }) {\n"
                         "  return <ul>{notes.map((note) => <NoteRow title={note} />)}</ul>;\n}\n"),
    "web/Badge.tsx": "export function ArchiveBadge() {\n  return null;\n}\n",
    "README.md": "The interface is written in TypeScript and renders each note as a row.\n",
    # Never searchable: a name defined only in protected places.
    "secrets.py": "class HiddenVault:\n    pass\n",
    "evals/answers.py": "class HiddenVault:\n    pass\n",
}


class IdentifierTests(unittest.TestCase):
    """Unquoted CamelCase names are exact-name searches, through the guarded dispatcher."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="localcodepilot_names_")
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        self.root = base / "repo"
        for relative, text in IDENTIFIERS.items():
            (self.root / relative).parent.mkdir(parents=True, exist_ok=True)
            (self.root / relative).write_text(text, encoding="utf-8")
        (base / "outside.py").write_text("class HiddenVault:\n    pass\n", encoding="utf-8")
        os.symlink(base / "outside.py", self.root / "web" / "linked.py")
        patched = patch.dict(repo.REPOSITORIES, {"localcodepilot": self.root}, clear=True)
        patched.start()
        self.addCleanup(patched.stop)

    def ask(self, question):
        with patch.object(locator.agent.existing_agent, "execute_approved_tool",
                          wraps=locator.agent.existing_agent.execute_approved_tool) as dispatcher, \
                patch.object(repo, "search_question_parts", wraps=repo.search_question_parts) as scan:
            report = chat.search_reply(question, invoke=NoModel())
        return report, dispatcher.call_count, scan.call_count

    def test_an_unquoted_camel_case_name_finds_its_definition(self):
        self.assertIsNone(locator.agent.explicit_identifier("Where is ArchiveBadge defined?"))  # the old gap
        report, literal, scans = self.ask("Where is ArchiveBadge defined?")
        self.assertEqual((literal, scans, report["status"], report["model_calls"]), (1, 0, locator.LOCATED, 0))
        self.assertIn("`ArchiveBadge` · `web/Badge.tsx` lines 1–3", report["answer"])
        self.assertIn("exact text", report["answer"])
        self.assertNotIn("defined in", report["answer"])

    def test_a_name_defined_twice_is_shown_as_ambiguous(self):
        report, literal, _ = self.ask("Where is NoteRow defined?")
        defined = {(m["path"], m["line"]) for m in report["matches"] if m["basis"] == "definition_literal"}
        self.assertEqual(defined, {("web/NoteRow.tsx", 1), ("web/legacy/NoteRow.jsx", 1)})
        self.assertIn("is defined in 2 places;** nothing here decides which one you meant", report["answer"])
        uses = [m for m in report["matches"] if m["path"] == "web/NoteList.tsx"]
        self.assertTrue(uses and all(m["basis"] == "literal" for m in uses))   # text matches, not calls

    def test_a_capitalised_word_that_nothing_defines_falls_back_to_the_question_words(self):
        report, literal, scans = self.ask("Which TypeScript component renders a note row?")
        self.assertEqual((literal, scans), (1, 1))
        self.assertNotIn("exact text", report["answer"])
        self.assertIn("`TypeScript` was searched as an exact name, but no definition", report["answer"])

    def test_names_defined_only_in_protected_files_are_never_found(self):
        report, literal, _ = self.ask("Where is HiddenVault defined?")
        self.assertEqual((literal, report["status"]), (1, locator.NO_MATCHES))
        self.assertIn("no definition of it was found", report["detail"])
        for forbidden in ("secrets.py", "evals/", "linked.py", "outside"):
            self.assertNotIn(forbidden, repr(report).replace(str(self.root), ""), forbidden)


class DefinitionSegmentationTests(unittest.TestCase):
    def test_python_blocks_come_from_the_syntax_tree(self):
        found = []
        source = FILES["uploads/guards.py"] + "\n\nclass Outer:\n    def method(self):\n        def helper():\n" \
                                              "            return 1\n        return helper()\n"
        blocks = repo._PythonBlocks(source, found.append)
        for number, line in enumerate(source.splitlines(), 1):
            blocks.line(number, line, set(), False)
        blocks.close()
        names = {(b["owner"], b["name"]): (b["start"], b["end"]) for b in found}
        self.assertEqual(names[(None, "deny_unsafe_upload")], (7, 11))  # despite the odd triple quotes
        self.assertIn(("Outer", "method"), names)                        # methods know their class
        self.assertNotIn((None, "helper"), names)                        # nested helpers stay inside
        self.assertNotIn(("Outer", "helper"), names)

    def test_synonyms_are_opt_in_and_never_double_count_one_concept(self):
        self.assertEqual(repo.term_alternatives("block", False), ("block",))
        self.assertIn("skip", repo.term_alternatives("block", True))
        self.assertEqual(repo.term_alternatives("send", True, ["send", "reques"]), ("send",))
        self.assertEqual(repo._stem("saved"), "save")


ARCHIVE = {  # more matching definitions than the answer shows, one longer than an excerpt
    "reports/archive_one.py": "def archive_report(report):\n    archived = dict(report)\n"
                              "    archived['report_archived'] = True\n    return archived\n",
    "reports/archive_two.py": "def archive_old_reports(reports):\n    return [r for r in reports if r.get('archived_report')]\n",
    "reports/archive_three.py": "def archive_report_batch(reports):\n    for report in reports:\n"
                                "        report['archive'] = True\n    return reports\n",
    "reports/archive_long.py": "def archive_report_history(reports):\n    archive = []\n"
                               + "".join(f"    archive.append(reports[{n}])  # report {n}\n" for n in range(30))
                               + "    return archive\n",
    "reports/archive_five.py": "class ReportArchive:\n    def archive(self, report):\n        self.report = report\n",
    "web/archive.ts": "export function archiveReport(report: string) {\n  return `archived ${report}`;\n}\n",
    "reports/settings.py": "ARCHIVE_REPORTS_DAYS = 30\nprint('archive report settings loaded')\n",
}
ARCHIVE_QUESTION = "Where are reports archived?"


class ViewCodeTests(unittest.TestCase):
    """"View code" for an answer's "Other candidates": one guarded read of the stored location,
    refused unless the code is still the code that was listed."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="localcodepilot_view_")
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.root = self.base / "repo"
        for relative, text in {**FILES, **ARCHIVE}.items():
            (self.root / relative).parent.mkdir(parents=True, exist_ok=True)
            (self.root / relative).write_text(text, encoding="utf-8")
        (self.base / "outside.py").write_text("def archive_report(report):\n    return 'outside'\n", encoding="utf-8")
        patched = patch.dict(repo.REPOSITORIES, {"localcodepilot": self.root}, clear=True)
        patched.start()
        self.addCleanup(patched.stop)
        self.report = chat.search_reply(ARCHIVE_QUESTION, invoke=NoModel())
        self.others = {o["name"]: o for o in self.report["others"]}

    def view(self, location):
        with patch.object(repo, "read_repository_snippet", wraps=repo.read_repository_snippet) as reader:
            shown = chat.view_location(location)
        self.assertLessEqual(reader.call_count, 2)  # one read (two only to stop at the end of a file)
        self.assertLessEqual(reader.call_count, locator.MAX_READS)
        self.assertEqual(shown["reads"], reader.call_count)
        return shown

    def lines(self, path):
        return (self.root / path).read_text(encoding="utf-8").splitlines()

    def test_other_candidates_are_recorded_exactly_as_listed(self):
        others = self.report["others"]
        self.assertEqual([o["n"] for o in others], list(range(1, len(others) + 1)))
        self.assertGreaterEqual(len(others), 3)
        listed = self.report["answer"].split("**Other candidates**", 1)[1]
        for o in others:   # each is a listed location, not one already shown as an excerpt
            self.assertIn(f"`{o['name']}` · `{o['path']}`", listed)
            self.assertFalse(any(c["path"] == o["path"] and c["anchor_line"] == o["line"] for c in self.report["context"]))
            self.assertEqual(o["text"], self.lines(o["path"])[o["line"] - 1][:240])
        self.assertNotIn("rows", str(others))   # their source is not read by the search

    def test_view_code_shows_current_lines_with_accurate_labels(self):
        for o in self.report["others"]:
            shown = self.view(o)
            self.assertEqual(shown["status"], locator.VIEW_OK, o["name"])
            rows = shown["rows"]
            self.assertLessEqual(len(rows), locator.EXCERPT_LINES)
            self.assertEqual((shown["path"], shown["start_line"], shown["anchor_line"]), (o["path"], o["line"], o["line"]))
            self.assertEqual(shown["end_line"], rows[-1]["line"])
            for row in rows:
                self.assertEqual(row["text"], self.lines(o["path"])[row["line"] - 1])
        long = self.view(self.others["archive_report_history"])
        self.assertEqual([r["line"] for r in long["rows"]], list(range(1, 21)))
        self.assertEqual(long["not_shown"], "lines 21–33 of this definition are not shown")
        self.assertEqual(self.view(self.others["archive_report"])["not_shown"], "")
        self.assertEqual(self.view({**self.others["archive_report_history"], "end_line": 21})["not_shown"],
                         "line 21 of this definition is not shown")

    def test_changed_moved_shortened_and_renamed_code_is_refused(self):
        one, long, batch = (self.others[n] for n in ("archive_report", "archive_report_history", "archive_report_batch"))
        path = self.root / one["path"]
        path.write_text("# a new first line\n" + path.read_text())                  # moved down
        self.assertEqual(self.view(one)["status"], locator.VIEW_CHANGED)
        path = self.root / batch["path"]
        path.write_text(path.read_text().replace("def archive_report_batch(reports):", "def archive_report_batch(items):"))
        self.assertEqual(self.view(batch)["status"], locator.VIEW_CHANGED)          # the listed line edited
        self.assertEqual(self.view({**long, "name": "archive_everything"})["status"], locator.VIEW_CHANGED)  # other name
        path = self.root / long["path"]
        path.write_text("\n".join(path.read_text().splitlines()[:10]) + "\n")        # file now ends inside it
        refused = self.view(long)
        self.assertEqual(refused["status"], locator.VIEW_CHANGED)
        self.assertNotIn("rows", refused)

    def test_deleted_symlinked_excluded_and_unauthorised_locations_are_refused(self):
        one, batch = self.others["archive_report"], self.others["archive_report_batch"]
        (self.root / one["path"]).unlink()
        self.assertEqual(self.view(one)["status"], locator.VIEW_UNAVAILABLE)
        (self.root / batch["path"]).unlink()
        os.symlink(self.base / "outside.py", self.root / batch["path"])            # same text, outside the root
        self.assertEqual(self.view({**batch, "line": 1, "text": "def archive_report(report):", "name": "archive_report"})
                         ["status"], locator.VIEW_UNAVAILABLE)
        for path in (".env", "secrets.py", "evals/answers.py", "../outside.py", "/etc/passwd", "reports/../../outside.py"):
            refused = self.view({**one, "path": path, "line": 1})
            self.assertEqual(refused["status"], locator.VIEW_UNAVAILABLE, path)
            self.assertNotIn("rows", refused)
        long = self.others["archive_report_history"]
        with patch.object(repo, "EXCLUDED_TOP_LEVEL", frozenset({"evals", "reports"})):   # excluded after the search
            self.assertEqual(self.view(long)["status"], locator.VIEW_UNAVAILABLE)

    def test_line_locations_and_invalid_stored_locations(self):
        line = {"path": "reports/settings.py", "line": 2, "basis": "line",
                "text": "print('archive report settings loaded')"}
        shown = self.view(line)
        self.assertEqual(shown["status"], locator.VIEW_OK)
        self.assertEqual([r["line"] for r in shown["rows"]], [1, 2])               # window clipped at the file end
        self.assertEqual(shown["not_shown"], "only this window around the listed line was read")
        for bad in ({**line, "line": "2"}, {**line, "line": 0}, {**line, "basis": "file"}, {**line, "text": None},
                    {**line, "basis": "definition", "end_line": 1}, {"path": 3}):
            self.assertEqual(self.view(bad)["status"], locator.VIEW_UNAVAILABLE, bad)
            self.assertEqual(self.view(bad)["reads"], 0)
        self.assertEqual(chat.view_location("reports/settings.py")["status"], locator.VIEW_UNAVAILABLE)


if __name__ == "__main__":
    unittest.main()
