"""Bounded, read-only source discovery for explicitly authorised repositories.

Phase 3D. This module does not call an LLM, execute repository code or write files.
Only a trusted application maintainer should change REPOSITORIES.
"""

import argparse
import ast
import json
import math
import os
import re
import stat
from collections.abc import Callable
from pathlib import Path

# Only named repositories in this registry may be accessed through public tools.
# Adding another project requires an explicit change to trusted application code.
REPOSITORIES = {"localcodepilot": Path(__file__).resolve().parents[1]}

SOURCE_SUFFIXES = frozenset({
    ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs",
    ".java", ".c", ".h", ".cpp", ".hpp", ".cs", ".rb", ".php",
    ".sql", ".sh", ".bash", ".css", ".html", ".md", ".rst",
    ".txt", ".toml", ".json", ".yaml", ".yml", ".xml",
})
SKIP_NAMES = frozenset({
    "node_modules", "venv", "__pycache__", "dist", "build", "target",
    "coverage", "vendor", "site-packages", ".git", ".venv",
    ".env", ".secrets", "secrets", "credentials", ".ssh",
})
# Security-sensitive filenames that may otherwise have an allowed extension.
SENSITIVE_BASENAME = re.compile(
    r"^(?:secrets?|credentials?|passwords?|tokens?|private[_-]?key|"
    r"id_rsa|id_ed25519)(?:[._-]|$)", re.IGNORECASE
)
# Top-level directories hidden from every public tool. evals/ holds benchmark
# questions and expected answers, which must never reach agent evidence.
# The benchmark loads its dataset directly from disk, not through this module.
EXCLUDED_TOP_LEVEL = frozenset({"evals"})

# Ranking only: test files stay searchable, but are ordered after implementation
# code unless the query itself mentions tests.
TEST_DIRECTORY_NAMES = frozenset({"test", "tests", "spec", "specs", "__tests__"})
TEST_FILENAME = re.compile(
    r"^tests?(?:_|\.[^.]+$)|_(?:test|spec)\.[^.]+$|\.(?:test|spec)\.[^.]+$",
    re.IGNORECASE,
)
# A line that declares a name: a keyword declaration (any indentation), or an
# UNINDENTED module-level assignment. Indented assignments are ordinary
# statements (e.g. `match = call(...)` inside a test) and are deliberately excluded.
DEFINITION_LINE = re.compile(
    r"^\s*(?:(?:export|default|async|static|public|private|protected|"
    r"pub(?:\([^)]*\))?)\s+)*"
    r"(?:def|class|function|func|fn|struct|interface|enum|trait|type)\s+"
    r"(?:\([^)]*\)\s*)?([A-Za-z_$][\w$]*)"
    r"|^(?:export\s+)?(?:(?:const|let|var)\s+)?([A-Za-z_$][\w$]*)\s*(?::[^=]*)?=(?!=)"
)

# Keyword fallback (used only after an exact search finds nothing). Generic English
# and question-scaffolding words; code vocabulary such as "repository" is kept.
FALLBACK_STOPWORDS = frozenset("""
a about after all also an and any are as at be been before but by can could did do
does for from had has have how if in into is it its just me my not of on or our out
should so some than that the their them then there these they this those to up use
used uses using via was we were what when where which while who why will with within
without would you your find locate show give tell explain actually exactly please here
file files line lines source code codebase function functions method methods defined
declared implemented identify identifies responsible cite cites citing actual guess
describe determine name names filename filenames python distinguish verify cannot say
retrieve retrieved happen happens through such being try tries trying lives located
thing things something place places
""".split())
FALLBACK_MAX_TERMS = 12
FALLBACK_MIN_TERMS_MATCHED = 2
_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
_FILE_MENTION = re.compile(r"[\w./-]*\w\.[A-Za-z0-9]+")
# The question asks for code (an implementation), not prose about it.
_CODE_REQUEST = re.compile(
    r"\b(?:functions?|methods?|class(?:es)?|def|implementations?|implemented|implements|"
    r"code|variables?|constants?)\b", re.IGNORECASE)
PROSE_SUFFIXES = frozenset({".md", ".rst", ".txt"})
_COMMENT = re.compile(r"^\s*(?:#|//|/\*|\*(?!\*?\s*[\w(])|<!--)")
_TRIPLE = re.compile(r'"""|\'\'\'')
# Declarations that are not executable implementation: imports, module-level
# constant assignments, and TypeScript interface/type declarations.
_DECLARATION = re.compile(
    r"^\s*(?:from\s+\S+\s+)?import\s|^[A-Z][A-Z0-9_]*\s*(?::[^=]*)?=(?!=)"
    r"|^\s*(?:export\s+)?(?:interface|type)\s+\w+")
_CONSTANT = re.compile(r"^([A-Z][A-Z0-9_]*)\s*(?::[^=]*)?=(?!=)")
# The question is about documentation, so prose must not be ranked down.
_DOCS_REQUEST = re.compile(r"\b(?:readme|docs?|documentation|docstrings?|comments?|guides?|markdown)\b",
                           re.IGNORECASE)
CODE, DECLARATION, PROSE = 0, 1, 2
MAX_POINTERS = 3  # per question part: best-scoring Python constants and docstring lines

MAX_DEPTH = 8
MAX_VISITED_ENTRIES = 4000
MAX_DIR_ENTRIES = 2000
MAX_FILES_CONSIDERED = 500
MAX_SINGLE_FILE_BYTES = 128 * 1024
MAX_TOTAL_READ_BYTES = 6 * 1024 * 1024
MAX_LIST_RESULTS = 100
MAX_SEARCH_RESULTS = 30
MAX_SNIPPET_LINES = 80

_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)


def _safe_name(name: str) -> bool:
    """Conservative exclusion; not a guarantee that source files lack secrets."""
    if not name or name.startswith(".") or name.lower() in SKIP_NAMES:
        return False
    lower = name.lower()
    if lower.endswith((".pem", ".key", ".p12", ".pfx")):
        return False
    return SENSITIVE_BASENAME.search(lower) is None


def _source_name(name: str) -> bool:
    return _safe_name(name) and Path(name).suffix.lower() in SOURCE_SUFFIXES


def _excluded_top_level(name: str) -> bool:
    # casefold: default macOS volumes resolve "EVALS" to the same directory.
    return name.casefold() in EXCLUDED_TOP_LEVEL


def _is_test_path(parts: tuple[str, ...]) -> bool:
    return any(p.casefold() in TEST_DIRECTORY_NAMES for p in parts[:-1]) or bool(
        TEST_FILENAME.search(parts[-1])
    )


def _defines(line: str, needle: str) -> bool:
    """True only when the line declares a name that contains the search text."""
    found = DEFINITION_LINE.match(line)
    return bool(found) and needle in (found.group(1) or found.group(2)).casefold()


def _root_fd(repository: str) -> int:
    if repository not in REPOSITORIES:
        raise PermissionError(f"Repository '{repository}' is not authorised")
    root = REPOSITORIES[repository]
    # O_NOFOLLOW prevents replacing the repository root with a symlink.
    return os.open(str(root), _DIR_FLAGS)


def _relative_parts(path: str) -> tuple[str, ...]:
    if not isinstance(path, str) or not path or "\\" in path or "\x00" in path:
        raise PermissionError("Invalid source path")
    parts = path.split("/")
    if path.startswith("/") or len(parts) > MAX_DEPTH + 1 or not all(
        p not in {"", ".", ".."} and _safe_name(p) for p in parts
    ) or not _source_name(parts[-1]) or _excluded_top_level(parts[0]):
        raise PermissionError("Path is not an authorised source file")
    return tuple(parts)


def _read_file(root_fd: int, parts: tuple[str, ...]) -> str | None:
    """Open each path component relative to a directory FD, never following links."""
    directory = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            new_directory = os.open(part, _DIR_FLAGS, dir_fd=directory)
            os.close(directory)
            directory = new_directory
        fd = os.open(parts[-1], _FILE_FLAGS, dir_fd=directory)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_SINGLE_FILE_BYTES:
                return None
            with os.fdopen(fd, "rb", closefd=False) as stream:
                data = stream.read(MAX_SINGLE_FILE_BYTES + 1)
            if len(data) > MAX_SINGLE_FILE_BYTES or b"\x00" in data:
                return None
            try:
                return data.decode("utf-8")
            except UnicodeDecodeError:
                return None
        finally:
            os.close(fd)
    except (OSError, ValueError):
        return None
    finally:
        os.close(directory)


class _Scan:
    def __init__(self):
        self.entries = 0
        self.files = 0
        self.truncated = False

    def walk(self, directory_fd: int, prefix: tuple[str, ...] = ()):
        if self.truncated:
            return
        try:
            with os.scandir(directory_fd) as stream:
                # Bound per-directory memory even for very large directories.
                entries = []
                for entry in stream:
                    if len(entries) == MAX_DIR_ENTRIES:
                        self.truncated = True
                        break
                    entries.append(entry)
        except OSError:
            self.truncated = True
            return

        for entry in sorted(entries, key=lambda item: item.name):
            if self.entries >= MAX_VISITED_ENTRIES or self.files >= MAX_FILES_CONSIDERED:
                self.truncated = True
                return
            self.entries += 1
            name = entry.name
            if not _safe_name(name) or (not prefix and _excluded_top_level(name)):
                continue
            try:
                if entry.is_symlink():
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if len(prefix) >= MAX_DEPTH:
                        self.truncated = True
                        continue
                    try:
                        child = os.open(name, _DIR_FLAGS, dir_fd=directory_fd)
                    except OSError:
                        continue
                    try:
                        yield from self.walk(child, prefix + (name,))
                    finally:
                        os.close(child)
                elif _source_name(name) and entry.is_file(follow_symlinks=False):
                    self.files += 1
                    yield prefix + (name,)
            except OSError:
                continue


def list_repository_files(repository: str = "localcodepilot", limit: int = 60) -> dict:
    """List matching source filenames (never read their contents)."""
    if not 1 <= limit <= MAX_LIST_RESULTS:
        raise ValueError(f"limit must be between 1 and {MAX_LIST_RESULTS}")
    root = _root_fd(repository)
    try:
        scanner = _Scan()
        paths = []
        # One extra result distinguishes a genuinely short list from a cut-off.
        for parts in scanner.walk(root):
            paths.append("/".join(parts))
            if len(paths) > limit:
                scanner.truncated = True
                break
        return {
            "repository": repository,
            "files": paths[:limit],
            "truncated": scanner.truncated,
            "visited_entries": scanner.entries,
        }
    finally:
        os.close(root)


def search_repository_code(
    query: str, repository: str = "localcodepilot", limit: int = 15
) -> dict:
    """Literal case-insensitive substring search over approved source files.

    Matching is unchanged: a result is a filename or line containing the query.
    Results are ordered deterministically: implementation files before test
    files (unless the query mentions tests), then lines declaring a name that
    contains the query, then scan order. Each rank retains at most `limit`
    matches, so a late higher-ranked match still displaces earlier ones while
    memory stays bounded.
    """
    if not isinstance(query, str) or not query.strip() or len(query) > 120 or "\n" in query:
        raise ValueError("Query must be 1–120 characters and contain no newline")
    if not 1 <= limit <= MAX_SEARCH_RESULTS:
        raise ValueError(f"limit must be between 1 and {MAX_SEARCH_RESULTS}")
    needle = query.casefold()
    tests_last = "test" not in needle
    # Rank order: source definition, source, test definition, test.
    ranks: tuple[list, list, list, list] = ([], [], [], [])
    found = 0

    def keep(match: dict, is_test: bool, is_definition: bool) -> None:
        nonlocal found
        found += 1
        rank = ranks[(2 if is_test else 0) + (0 if is_definition else 1)]
        if len(rank) < limit:
            rank.append(match)

    root = _root_fd(repository)
    total_bytes = 0
    files_skipped = 0
    stopped_at_bound = False
    scanner = _Scan()
    try:
        for parts in scanner.walk(root):
            path = "/".join(parts)
            is_test = tests_last and _is_test_path(parts)
            if needle in path.casefold():
                keep({"path": path, "line": None, "kind": "filename", "text": ""},
                     is_test, False)
            content = _read_file(root, parts)
            if content is None:
                files_skipped += 1
                continue
            total_bytes += len(content.encode("utf-8"))
            if total_bytes > MAX_TOTAL_READ_BYTES:
                stopped_at_bound = True
                break
            for number, line in enumerate(content.splitlines(), 1):
                if needle in line.casefold():
                    keep({
                        "path": path,
                        "line": number,
                        "kind": "content",
                        "text": line[:240],
                    }, is_test, _defines(line, needle))
        stopped_at_bound = stopped_at_bound or scanner.truncated
        return {
            "repository": repository,
            "query": query,
            "matches": [match for rank in ranks for match in rank][:limit],
            # Results may be incomplete: more matches than returned, or the scan
            # stopped at a resource bound before every eligible file was searched.
            "truncated": found > limit or stopped_at_bound,
            # Counted over the scanned portion only; a lower bound if not complete.
            "matches_found": found,
            # True only if every eligible file was walked, read and searched.
            "scan_complete": not stopped_at_bound and files_skipped == 0,
            "files_considered": scanner.files,
            "files_skipped": files_skipped,
            "bytes_read": total_bytes,
        }
    finally:
        os.close(root)


def _stem(word: str) -> str:
    """Crude, deterministic prefix stem: always a prefix of the word itself."""
    for suffix in ("ations", "ation", "ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)][:6]
    if word.endswith("ed") and len(word) >= 5:  # "saved" -> "save", "named" -> "name"
        word = word[:-1]
    return word[:6]


def fallback_terms(*texts: str) -> tuple[list[str], list[str]]:
    """Split free text into (keyword stems, mentioned source filenames).

    Identifiers are split on case and underscores ("check_tool" -> check, tool),
    so invented identifiers still contribute their component words.
    """
    terms: list[str] = []
    files: list[str] = []
    for text in texts:
        for mention in _FILE_MENTION.findall(text):
            if Path(mention).suffix.lower() in SOURCE_SUFFIXES and mention not in files:
                files.append(mention.lstrip("./"))
        text = _FILE_MENTION.sub(
            lambda m: " " if Path(m.group(0)).suffix.lower() in SOURCE_SUFFIXES else m.group(0),
            text)
        for chunk in re.split(r"[\W_]+", text):
            for word in _WORD.findall(chunk):
                word = word.casefold()
                if len(word) >= 3 and not word.isdigit() and word not in FALLBACK_STOPWORDS:
                    stem = _stem(word)
                    if stem not in terms:
                        terms.append(stem)
    # A term containing another adds no evidence ("parse" given "pars"): drop it.
    terms = [t for t in terms if not any(o != t and o in t for o in terms)]
    return terms[:FALLBACK_MAX_TERMS], files


def search_repository_terms(
    question: str, query: str = "", repository: str = "localcodepilot", limit: int = 8,
    prefer_code: bool | None = None,
) -> dict:
    """Bounded keyword fallback for when an exact search found nothing.

    Uses the same scanner, exclusions, symlink protection and resource bounds as
    search_repository_code. A line is a candidate only if it contains at least
    FALLBACK_MIN_TERMS_MATCHED distinct keyword stems. Candidates are ranked:
    implementation before tests (as in search_repository_code); if code is
    preferred (by default: the question asks for code), executable lines before
    declarations (imports, module constants, type declarations) before prose
    (documentation files, comments and Python docstrings); then by the summed
    rarity of the stems matched (a stem found on few lines of the scanned files
    outweighs a common one, so generic words cannot outrank distinctive ones);
    then lines in a file the question names, then declarations, then scan
    order. Results are candidate LOCATIONS for review, not answers.
    """
    for text, cap in ((question, 2000), (query, 120)):
        if not isinstance(text, str) or len(text) > cap or "\x00" in text:
            raise ValueError("Fallback text must be a bounded string")
    terms, files = fallback_terms(question, query)
    if prefer_code is None:
        prefer_code = bool(_CODE_REQUEST.search(question))
    scan = _term_scan([(terms, prefer_code)], files, repository, limit)
    part = scan.pop("parts")[0]
    return {"repository": repository, "search_mode": "keyword_fallback", "terms": terms,
            "file_hints": files, "min_terms_matched": FALLBACK_MIN_TERMS_MATCHED,
            "matches": part["matches"], **scan, "truncated": scan["truncated"] or part["truncated"],
            "matches_found": part["matches_found"]}


def search_question_parts(
    parts: list[str], repository: str = "localcodepilot", limit: int = 8,
    prefer_code: bool = True, synonyms: bool = False,
) -> dict:
    """Keyword candidates for several parts of one question in ONE bounded scan
    (so the cumulative cost is that of a single search). Each part is ranked as
    in search_repository_terms; prose is never ranked down if the question asks
    about documentation. Each part also reports up to MAX_POINTERS 'pointers':
    its best-scoring Python module-constant and docstring/comment lines, which
    name code without being implementation themselves."""
    if (not isinstance(parts, list) or not 1 <= len(parts) <= 5
            or any(not isinstance(p, str) or len(p) > 2000 or "\x00" in p for p in parts)):
        raise ValueError("Question parts must be 1-5 bounded strings")
    docs = any(_DOCS_REQUEST.search(p) for p in parts)
    groups, hints = [], []
    for part in parts:
        terms, files = fallback_terms(part)
        groups.append((terms, prefer_code and not docs))
        hints += [f for f in files if f not in hints]
    scan = _term_scan(groups, hints, repository, limit, synonyms=synonyms)
    for part, text in zip(scan["parts"], parts):
        part["text"] = text
    return {"repository": repository, "file_hints": hints,
            "min_terms_matched": FALLBACK_MIN_TERMS_MATCHED, **scan}


MAX_DEFINITION_CANDIDATES = 600  # per question part, kept during the scan (bounded memory)
DEFINITION_SUFFIXES = (".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")
_PY_DEFINITION = re.compile(r"^(\s*)(?:async\s+def|def|(class))\s+([A-Za-z_]\w*)")
_JS_DEFINITIONS = (
    re.compile(r"^(\s*)(?:export\s+)?(?:default\s+)?(?:abstract\s+)?(class)\s+([A-Za-z_$][\w$]*)"),
    re.compile(r"^(\s*)(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*()([A-Za-z_$][\w$]*)"),
    re.compile(r"^(\s*)(?:export\s+)?(?:const|let|var)\s+()([A-Za-z_$][\w$]*)\s*(?::\s*[^=]+?)?\s*=\s*"
               r"(?:async\s*)?(?:function\b|\(|[A-Za-z_$][\w$]*\s*=>)"),
    re.compile(r"^(\s+)(?:(?:public|private|protected|static|async|override|readonly)\s+)*()"
               r"([A-Za-z_$][\w$]*)\s*\([^;]*\)\s*(?::\s*[^{;]+)?\{\s*$"),
)
_NOT_METHODS = frozenset({"if", "for", "while", "switch", "catch", "function", "return", "with", "else"})
LENGTH_PENALTY = 0.25    # score / (1 + LENGTH_PENALTY * log2(1 + lines / average lines))
FILE_FIELD_WEIGHT = 0.3  # stems found only in a file's path or opening docstring/comment
TEXT_WEIGHT = 0.5        # stems found in a definition only inside string literals, comments or docstrings
# Generic programming vocabulary (no repository-specific names): a question stem in
# a group also matches source containing any other member, so a behaviour can be
# described in the user's words ("blocked") rather than the code's ("skip", "exclude").
# Used only when a caller asks for it (source-first code discovery).
# The first groups are ACTIONS: a question using one asks where that action is
# performed, so definitions that perform it in executable code rank first.
ACTION_SYNONYMS = (
    ("block", "forbid", "deny", "deni", "refus", "reject", "preven", "disall", "exclud", "skip", "ignor"),
    ("read", "load", "open", "fetch", "retrie"),
    ("save", "stor", "persis", "writ", "wrote", "insert"),
    ("send", "post", "reques", "invok", "dispat", "submit"),
    ("delet", "remov", "eras", "unlink", "purge"),
    ("check", "valid", "verif", "ensur"),
    ("pars", "extrac"),
)
CODE_SYNONYMS = ACTION_SYNONYMS + (
    ("error", "except", "fail", "raise"),
    ("sensit", "secret", "creden", "passwo", "privat"),
    ("symbol", "symlin", "nofoll"),
    ("config", "settin", "option"),
    ("limit", "bound", "maximu"),
)


def _in_group(term: str, group: tuple[str, ...]) -> bool:
    return any(term.startswith(m) or m.startswith(term) for m in group)


def term_alternatives(term: str, synonyms: bool, terms: list[str] = ()) -> tuple[str, ...]:
    """The substrings that count as `term` being present in a line. A group that
    holds two of the question's own stems is not used for either (the question
    already names the concept twice; one word must not count as both)."""
    if not synonyms:
        return (term,)
    found = [term]
    for group in CODE_SYNONYMS:
        if _in_group(term, group) and not any(o != term and _in_group(o, group) for o in terms):
            found += [m for m in group if m not in found]
    return tuple(found)


# Object set-up rather than behaviour: ranked after operation bodies in source-first discovery.
INITIALISERS = frozenset({"__init__", "__new__", "__post_init__", "setUp", "constructor"})


def is_action(term: str) -> bool:
    return any(_in_group(term, group) for group in ACTION_SYNONYMS)


_STRING_LITERAL = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`(?:\\.|[^`\\])*`')


_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def word_parts(text: str) -> str:
    """Casefolded text with camelCase parts separated ("HTTPRequest" -> "http request"),
    so a match can be required to start a word or identifier part."""
    return _CAMEL.sub(" ", text).casefold()


def code_part(line: str, python: bool) -> str:
    """The executable part of one source line: string literals that contain
    whitespace (messages, sentences, SQL) blanked, and a trailing comment removed.
    Single-token literals ("cross-site", "GET") are values the code works with
    and stay. A line-level approximation; multi-line strings and comment lines
    are handled by the scanner."""
    code = _STRING_LITERAL.sub(lambda m: " " if re.search(r"\s", m.group(0)) else m.group(0), line)
    cut = code.find("#") if python else code.find("//")
    return code if cut < 0 else code[:cut]


def _definition_start(line: str, python: bool) -> tuple[int, str, str] | None:
    """(indent, 'class' | 'function', name) for a line that opens a definition."""
    for pattern in ((_PY_DEFINITION,) if python else _JS_DEFINITIONS):
        found = pattern.match(line)
        if found and found.group(3) not in _NOT_METHODS:
            return len(found.group(1).expandtabs()), "class" if found.group(2) else "function", found.group(3)
    return None


class _Blocks:
    """Definition blocks of one file, segmented by definition lines and indentation
    while the file is scanned. Each line is attributed to its innermost block,
    except that a Python function nested in a function belongs to the outer one
    (a local helper is part of its function). Finished blocks go to `sink`."""

    def __init__(self, python: bool, sink: Callable[[dict], None]):
        self.python, self.sink, self.stack = python, sink, []

    def line(self, number: int, line: str, present: set[str], in_string: bool,
             code: set[str] = frozenset()) -> None:
        stripped = line.strip()
        comment = stripped.startswith("#") if self.python else stripped.startswith(("//", "/*", "*"))
        if stripped and not in_string and not comment:
            indent = len(line) - len(line.lstrip())
            indent = len(line[:indent].expandtabs())
            while self.stack and indent <= self.stack[-1]["indent"]:
                top = self.stack[-1]
                if indent == top["indent"] and stripped[0] in ")]}":
                    if self.python or stripped.endswith(("{", "(", "=>")):
                        break  # a signature or header continues at the definition's indentation
                    top["end"] = number  # the closing brace belongs to the block
                    self._attribute(top, number, present, True, code)
                    self.sink(self.stack.pop())
                    return
                self.sink(self.stack.pop())
            opened = _definition_start(line, self.python)
            if opened and not (self.python and self.stack and self.stack[-1]["kind"] == "function"):
                indent, kind, name = opened
                owner = self.stack[-1]["name"] if self.stack and self.stack[-1]["kind"] == "class" else None
                self.stack.append({"indent": indent, "kind": kind, "name": name, "owner": owner,
                                   "start": number, "end": number, "text": line[:240], "hits": set(),
                                   "code_hits": set(), "name_hits": {t for t in present if t in name.casefold()},
                                   "best": (0, number)})
        if self.stack:
            self._attribute(self.stack[-1], number, present, bool(stripped), code)

    @staticmethod
    def _attribute(block: dict, number: int, present: set[str], content: bool = True,
                   code: set[str] = frozenset()) -> None:
        if content:
            block["end"] = number
        block["hits"] |= present
        block["code_hits"] |= code
        if len(present) > block["best"][0]:
            block["best"] = (len(present), number)

    def current(self) -> dict | None:
        return self.stack[-1] if self.stack else None

    def close(self) -> None:
        while self.stack:
            self.sink(self.stack.pop())


class _PythonBlocks:
    """Definition blocks of a Python file from its syntax tree (parsed only, never
    run): module functions, classes and the methods of classes, each with its exact
    line range. Lines go to the innermost of these; nested functions stay part of
    their function. Same interface as _Blocks."""

    _COMPOUND = ("body", "orelse", "handlers", "finalbody")

    def __init__(self, content: str, sink: Callable[[dict], None]):
        self.sink, self.blocks, self.owner, self.last = sink, [], {}, None
        lines = content.splitlines()
        tree = ast.parse(content)
        self._visit(tree.body, None, lines)
        self.string_lines = set()  # lines of multi-line string literals (docstrings), from the tree
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and (node.end_lineno or node.lineno) > node.lineno):
                self.string_lines.update(range(node.lineno, node.end_lineno + 1))

    def _visit(self, body: list, owner: str | None, lines: list[str]) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                start, end = node.lineno, node.end_lineno or node.lineno
                self.owner.update(dict.fromkeys(range(start, end + 1), len(self.blocks)))
                self.blocks.append({"kind": "class" if isinstance(node, ast.ClassDef) else "function",
                                    "name": node.name, "owner": owner, "start": start, "end": end,
                                    "text": lines[start - 1][:240] if start <= len(lines) else "",
                                    "hits": set(), "code_hits": set(), "name_hits": set(), "best": (0, start)})
                if isinstance(node, ast.ClassDef):
                    self._visit(node.body, node.name, lines)
            elif not isinstance(node, ast.Lambda):  # e.g. definitions inside a module-level if/try
                for field in self._COMPOUND:
                    inner = getattr(node, field, None)
                    if isinstance(inner, list):
                        self._visit([n for n in inner if isinstance(n, ast.AST)], owner, lines)

    def line(self, number: int, line: str, present: set[str], in_string: bool,
             code: set[str] = frozenset()) -> None:
        index = self.owner.get(number)
        self.last = None if index is None else self.blocks[index]
        if self.last is None:
            return
        if number == self.last["start"]:
            self.last["name_hits"] = {t for t in present if t in self.last["name"].casefold()}
        _Blocks._attribute(self.last, number, present, False, code)

    def current(self) -> dict | None:
        return self.last

    def close(self) -> None:
        for block in self.blocks:
            self.sink(block)


def _line_kind(line: str, prose: bool) -> int:
    return PROSE if prose else DECLARATION if _DECLARATION.match(line) else CODE


def _term_scan(groups: list[tuple[list[str], bool]], files: list[str], repository: str,
               limit: int, synonyms: bool = False) -> dict:
    """One bounded pass over the approved files, ranking candidate lines for each
    (terms, prefer_code) group. See search_repository_terms for the ranking.

    The same pass ranks DEFINITIONS (Python and JavaScript/TypeScript functions,
    methods and classes, found by their definition lines and indentation): a
    definition is scored by the rarity of the stems in its own lines and name
    (each stem once), plus FILE_FIELD_WEIGHT for stems found only in its scope (its
    file's path or opening docstring, or its enclosing class's name), with a gentle
    length normalisation (see definition_score). At least one
    matched stem must be in the definition itself. With `synonyms`, a stem also
    matches the other members of its CODE_SYNONYMS group, and every match must
    start a word or identifier part ("stor" matches "self.store" and
    "_report_for_storage", not "history"; "load" does not match "payload").

    A stem found in a definition only inside string literals, comments or
    docstrings counts TEXT_WEIGHT of its rarity: such a definition MENTIONS the
    words (an error message, a log line, a test's input) rather than doing what
    they describe, and is reported as evidence "text" and ranked after every
    definition with executable matches ("code"). When the question names an
    In source-first discovery (`synonyms`), constructors and whole classes (set-up
    and containers, whose methods are candidates of their own) follow the
    functions and methods."""
    if not 1 <= limit <= MAX_SEARCH_RESULTS:
        raise ValueError(f"limit must be between 1 and {MAX_SEARCH_RESULTS}")
    live = [i for i, (terms, _) in enumerate(groups) if len(terms) >= FALLBACK_MIN_TERMS_MATCHED]
    stats = {"truncated": False, "scan_complete": False, "files_considered": 0,
             "files_skipped": 0, "bytes_read": 0}
    empty = [{"terms": terms, "matches": [], "pointers": [], "matches_found": 0, "truncated": False,
              "definitions": [], "enclosing": {}, "absent_terms": [], "term_places": {}}
             for terms, _ in groups]
    if not live:
        os.close(_root_fd(repository))  # still enforce authorisation
        return {**stats, "parts": empty}  # too little signal; never guess from a single word
    all_terms = list(dict.fromkeys(t for i in live for t in groups[i][0]))
    start = r"(?<![a-z])" if synonyms else ""  # source-first: matches start a word or identifier part
    fold = word_parts if synonyms else str.casefold
    finders = {t: re.compile(start + "(?:" + "|".join(map(re.escape, term_alternatives(
        t, synonyms, next((g[0] for g in groups if t in g[0]), [])))) + ")") for t in all_terms}
    tests_last = {i: not any(t.startswith("test") for t in groups[i][0]) for i in live}
    # Bounded buckets keyed by everything the rank depends on (including the exact
    # set of stems hit): each keeps <= limit lines, so a late, better-ranked line
    # is never crowded out, and the rarity weights can be applied after the scan.
    buckets: dict[int, dict[tuple, list]] = {i: {} for i in live}
    pointers: dict[int, dict[tuple, list]] = {i: {} for i in live}
    found = dict.fromkeys(live, 0)
    lines_with = dict.fromkeys(all_terms, 0)  # document frequency, counted per line
    # Where each term occurs at all (file path or line): "source", "test" or "docs"
    # files. A fact for the caller, never a ranking input.
    places: dict[str, set[str]] = {t: set() for t in all_terms}
    definitions: dict[int, list] = {i: [] for i in live}
    enclosing: dict[int, dict[str, dict]] = {i: {} for i in live}
    block_count = [0, 0]  # definition blocks seen, and their total lines (for length normalisation)

    def finished(block: dict, path: str, is_test_path: bool, named: bool, file_terms: set) -> None:
        block_count[0] += 1
        block_count[1] += block["end"] - block["start"] + 1
        for i in live:
            hit = tuple(t for t in groups[i][0] if t in block["hits"])
            owner = word_parts(block["owner"]) if block["owner"] else ""
            scope = file_terms | {t for t in groups[i][0] if owner and finders[t].search(owner)}
            from_file = tuple(t for t in groups[i][0] if t in scope and t not in block["hits"])
            if not hit or len(hit) + len(from_file) < FALLBACK_MIN_TERMS_MATCHED:
                continue
            block["file_hits"] = {**block.get("file_hits", {}), i: from_file}
            in_code = block["code_hits"] | block["name_hits"]
            text_only = not any(t in in_code for t in hit)
            # Set-up and containers: constructors and whole classes follow the functions and
            # methods (which are candidates of their own); source-first discovery only.
            idle = synonyms and (block["kind"] == "class" or block["name"] in INITIALISERS)
            candidates = definitions[i]
            candidates.append(((tests_last[i] and is_test_path, text_only, idle), not named, path, block, hit))
            if len(candidates) > MAX_DEFINITION_CANDIDATES:  # keep the broadest matches
                candidates.sort(key=lambda c: (c[0], -len(c[4])))
                del candidates[MAX_DEFINITION_CANDIDATES // 2:]

    total_lines = total_bytes = files_skipped = 0
    stopped_at_bound = False
    root = _root_fd(repository)
    scanner = _Scan()
    try:
        for parts in scanner.walk(root):
            path = "/".join(parts)
            named = any(path == f or path.endswith("/" + f) for f in files)
            is_test_path = _is_test_path(parts)
            prose_file = Path(path).suffix.lower() in PROSE_SUFFIXES
            python = path.endswith((".py", ".pyi"))
            content = _read_file(root, parts)
            if content is None:
                files_skipped += 1
                continue
            total_bytes += len(content.encode("utf-8"))
            if total_bytes > MAX_TOTAL_READ_BYTES:
                stopped_at_bound = True
                break
            in_string = False  # inside a Python triple-quoted string (docstring)
            file_terms = {t for t in all_terms if finders[t].search(fold(path))}
            place = "test" if is_test_path else "docs" if prose_file else "source"
            for t in file_terms:
                places[t].add(place)
            header = True  # still in the file's opening docstring/comments and imports
            blocks = None
            if path.endswith(DEFINITION_SUFFIXES):
                sink = lambda b, p=path, t=is_test_path, n=named, f=file_terms: finished(b, p, t, n, f)  # noqa: E731
                try:
                    blocks = _PythonBlocks(content, sink) if python else _Blocks(False, sink)
                except (SyntaxError, ValueError, RecursionError, MemoryError):
                    blocks = _Blocks(True, sink)  # unparsable Python: indentation only
            for number, line in enumerate(content.splitlines(), 1):
                total_lines += 1
                starts_in_string = in_string
                quotes = len(_TRIPLE.findall(line)) if python else 0
                prose = prose_file or in_string or quotes > 0 or bool(_COMMENT.match(line))
                if quotes % 2:
                    in_string = not in_string
                folded = fold(line)
                present = {t for t in all_terms if finders[t].search(folded)}
                for t in present:
                    lines_with[t] += 1
                    places[t].add(place)
                if isinstance(blocks, _PythonBlocks):  # exact string ranges, not the triple-quote count
                    textual = number in blocks.string_lines or bool(_COMMENT.match(line))
                else:
                    textual = prose
                executable = code_part(folded, python) if present and not textual else ""
                code = {t for t in present if finders[t].search(executable)} if executable else set()
                if header and line.strip():
                    if prose:
                        file_terms |= present
                    elif not re.match(r"\s*(?:import|from|export\s+\*|[\"']use strict)\b", line):
                        header = False
                if blocks:
                    blocks.line(number, line, present, starts_in_string, code)
                if len(present) < FALLBACK_MIN_TERMS_MATCHED:
                    continue
                kind = _line_kind(line, prose)
                for i in live:
                    hit = tuple(t for t in groups[i][0] if t in present)
                    if len(hit) < FALLBACK_MIN_TERMS_MATCHED:
                        continue
                    found[i] += 1
                    is_test = tests_last[i] and is_test_path
                    defines = any(_defines(line, t) for t in hit)
                    match = {"path": path, "line": number, "kind": "content", "text": line[:240],
                             "match_type": "keyword_fallback", "matched_terms": list(hit)}
                    if synonyms:  # source-first discovery only: what kind of evidence this line is
                        match.update(test=is_test_path, evidence="code" if code & set(hit) else "text")
                    key = (is_test, kind if groups[i][1] else 0, hit, not named, not defines)
                    bucket = buckets[i].setdefault(key, [])
                    if len(bucket) < limit:
                        bucket.append(match)
                        top = blocks.current() if blocks else None
                        if top:
                            enclosing[i][f"{path}:{number}"] = {
                                "name": f"{top['owner']}.{top['name']}" if top["owner"] else top["name"],
                                "definition": top["kind"], "line": top["start"]}
                    pointer = (python and not is_test_path
                               and (kind == PROSE or _CONSTANT.match(line) is not None))
                    if pointer:
                        slot = pointers[i].setdefault((hit, not named), [])
                        if len(slot) < MAX_POINTERS:
                            slot.append({**match, "line_kind": "prose" if kind == PROSE else "constant"})
            if blocks:
                blocks.close()
        stopped_at_bound = stopped_at_bound or scanner.truncated
    finally:
        os.close(root)
    weight = {t: math.log((total_lines + 1) / (lines_with[t] + 1)) for t in all_terms}
    score = lambda hit: -round(sum(weight[t] for t in hit), 6)  # noqa: E731
    average = block_count[1] / block_count[0] if block_count[0] else 1.0

    def definition_score(block: dict, hit: tuple, i: int) -> float:
        """Rarity of the matched stems, each counted ONCE at its strongest evidence
        (executable code or the definition's name: 1; only inside its strings or
        comments: TEXT_WEIGHT; only in its scope, i.e. its file's path or header or
        its enclosing class's name: FILE_FIELD_WEIGHT; a name is not counted twice,
        since a name does not prove what the code does), with a
        gentle penalty for length, so a long function does not win just by
        containing more words and a short one is not favoured for being short."""
        length = block["end"] - block["start"] + 1
        code = block["code_hits"] | block["name_hits"]
        # Each question term counts once, at its strongest evidence: executable code or
        # the definition's own name; else text inside it; else (below) its scope.
        own = sum(weight[t] * (1 if t in code else TEXT_WEIGHT) for t in hit)
        return ((own + FILE_FIELD_WEIGHT * sum(weight[t] for t in block["file_hits"][i]))
                / (1 + LENGTH_PENALTY * math.log2(1 + length / average)))

    is_test_path_of = lambda path: _is_test_path(tuple(path.split("/")))  # noqa: E731
    out = list(empty)
    for i in live:
        terms = groups[i][0]
        ranked_definitions = sorted(definitions[i], key=lambda c: (
            c[0], c[1], -round(definition_score(c[3], c[4], i), 6), c[2], c[3]["start"]))[:limit]
        order = sorted(buckets[i], key=lambda k: (k[0], k[1], score(k[2]), k[3], k[4], terms.index(k[2][0])))
        ranked_pointers = sorted(pointers[i], key=lambda k: (score(k[0]), k[1], terms.index(k[0][0])))
        out_matches = [m for k in order for m in buckets[i][k]][:limit]
        out[i] = {"terms": terms, "matches": out_matches,
                  "pointers": [m for k in ranked_pointers for m in pointers[i][k]][:MAX_POINTERS],
                  "matches_found": found[i], "truncated": found[i] > limit,
                  "definitions": [{
                      "path": path, "line": block["start"], "end_line": block["end"], "kind": "content",
                      "text": block["text"], "match_type": "definition", "definition": block["kind"],
                      "name": f"{block['owner']}.{block['name']}" if block["owner"] else block["name"],
                      "matched_terms": list(hit), "name_terms": [t for t in hit if t in block["name_hits"]],
                      "file_terms": list(block["file_hits"][i]),
                      "text_terms": [t for t in hit if t not in block["code_hits"] | block["name_hits"]],
                      "evidence": "text" if tier[1] else "code", "test": is_test_path_of(path),
                      "setup_or_container": tier[2],
                      "best_line": block["best"][1], "score": round(definition_score(block, hit, i), 3)}
                      for tier, _, path, block, hit in ranked_definitions],
                  "absent_terms": [t for t in terms if not lines_with[t]],
                  "term_places": {t: sorted(places[t]) for t in terms},
                  "enclosing": {k: v for k, v in enclosing[i].items()
                                if any(f"{m['path']}:{m['line']}" == k for m in out_matches)}}
    stats.update({"truncated": stopped_at_bound, "scan_complete": not stopped_at_bound and files_skipped == 0,
                  "files_considered": scanner.files, "files_skipped": files_skipped,
                  "bytes_read": total_bytes})
    return {**stats, "parts": out}


def read_repository_snippet(
    path: str, start_line: int, end_line: int,
    repository: str = "localcodepilot",
) -> dict:
    """Read a bounded, numbered excerpt from one authorised UTF-8 source file."""
    if not isinstance(start_line, int) or not isinstance(end_line, int) or (
        start_line < 1 or end_line < start_line or end_line - start_line + 1 > MAX_SNIPPET_LINES
    ):
        raise ValueError(f"Request 1–{MAX_SNIPPET_LINES} consecutive lines")
    parts = _relative_parts(path)
    root = _root_fd(repository)
    try:
        content = _read_file(root, parts)
    finally:
        os.close(root)
    if content is None:
        raise PermissionError("Source is unavailable, excluded, or exceeds size limits")
    lines = content.splitlines()
    if start_line > len(lines) or end_line > len(lines):
        raise ValueError(f"Requested range is outside file ({len(lines)} lines)")
    return {
        "repository": repository,
        "path": path,
        "start_line": start_line,
        "end_line": end_line,
        "lines": [
            {"line": n, "text": lines[n - 1]}
            for n in range(start_line, end_line + 1)
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listed = commands.add_parser("list", help="List permitted source files")
    listed.add_argument("--repo", default="localcodepilot")
    listed.add_argument("--limit", type=int, default=60)
    searched = commands.add_parser("search", help="Search permitted source contents")
    searched.add_argument("query")
    searched.add_argument("--repo", default="localcodepilot")
    searched.add_argument("--limit", type=int, default=15)
    snippet = commands.add_parser("snippet", help="Read source lines with line numbers")
    snippet.add_argument("path")
    snippet.add_argument("start", type=int)
    snippet.add_argument("end", type=int)
    snippet.add_argument("--repo", default="localcodepilot")
    args = parser.parse_args()
    try:
        if args.command == "list":
            result = list_repository_files(args.repo, args.limit)
        elif args.command == "search":
            result = search_repository_code(args.query, args.repo, args.limit)
        else:
            result = read_repository_snippet(args.path, args.start, args.end, args.repo)
    except (PermissionError, ValueError, OSError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
