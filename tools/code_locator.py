"""Source-first code discovery for Search Codebase (no model call).

A location question ("Where is ...?", "Which function ...?") is answered with
the strongest candidate locations and their actual source, read through the
permission-checked repository layer, labelled with real line numbers and the
reason each was found. Nothing here asks a model, writes code, or claims that
one function calls another. Explanation requests keep using the model path.

Bounds per question: at most one literal search through the allowlisted
dispatcher (for a code-like name written in the question), at most one bounded
keyword scan, and at most MAX_READS snippet reads of at most EXCERPT_LINES lines.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if __package__:
    from . import structured_agent as agent
else:  # pragma: no cover
    import structured_agent as agent

repo = agent.existing_agent.repo
LOCATED = "SOURCE_LOCATIONS_FOUND"
# Missing evidence, never a claim of absence: only mentions matched, or a word of the
# question is not in the source code (nowhere, or only in tests or documentation).
NO_CONFIDENT = "NO_CONFIDENT_IMPLEMENTATION"
NO_MATCHES = "NO_MATCHES"
MAX_EXCERPTS = 3
MAX_OTHER = 5
MAX_READS = agent.CONTEXT_MAX_READS
EXCERPT_LINES = agent.CONTEXT_LINES
MAX_ANSWER_CHARS = 11000  # below chat_service.MAX_REPLY_CHARS, so the Markdown is never cut

# Explicit requests for an explanation keep the model path; everything else
# (where / which / find / show / list ...) is answered source-first.
_EXPLAIN = re.compile(
    r"\b(?:explain\w*|why|walk\s+(?:me\s+)?through|describe|summari[sz]e|cite|"
    r"how\s+(?:does|do|did|is|are|was|were|can|could|would|should|will)|"
    r"what\s+(?:does|do|did|happens)|tell\s+me\s+(?:about|how|why))\b", re.IGNORECASE)
_LANGUAGES = {".py": "python", ".pyi": "python", ".js": "javascript", ".jsx": "jsx", ".mjs": "javascript",
              ".cjs": "javascript", ".ts": "typescript", ".tsx": "tsx", ".md": "markdown", ".json": "json",
              ".sql": "sql", ".sh": "bash", ".css": "css", ".html": "html"}


def wants_explanation(question: str) -> bool:
    return bool(_EXPLAIN.search(question))


@dataclass
class Located:
    status: str
    answer: str = ""
    detail: str = ""
    terms: list[str] = field(default_factory=list)
    candidates: list[dict[str, Any]] = field(default_factory=list)
    excerpts: list[dict[str, Any]] = field(default_factory=list)
    truncated: bool = False
    dispatcher_calls: int = 0
    keyword_scans: int = 0
    reads: int = 0
    others: list[dict[str, Any]] = field(default_factory=list)  # "Other candidates" as listed in the answer


# ---------------------------------------------------------------- candidates

def _definition_pattern(name: str) -> re.Pattern:
    last = re.escape(name.split(".")[-1].removesuffix("()"))
    return re.compile(rf"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?(?:def|class|function)\s+{last}\b|"
                      rf"^\s*(?:export\s+)?(?:const|let|var)\s+{last}\s*[:=]")


# A capitalised CamelCase word with at least two humps (ConversationRow, XMLHttpRequest);
# all-capital acronyms and ordinary capitalised words are not names. Only questions with
# no backticked, snake_case or camelCase name reach this (structured_agent handles those).
_CAPITALISED = re.compile(r"\b[A-Z][A-Za-z0-9]*[a-z][A-Za-z0-9]*[A-Z][A-Za-z0-9]*\b")


def capitalised_identifier(question: str) -> str | None:
    """The first unquoted CamelCase name in the question, e.g. ConversationRow."""
    found = _CAPITALISED.search(question)
    return found.group(0) if found and len(found.group(0)) <= agent.MAX_SEARCH_QUERY_CHARS else None


def _literal_candidates(name: str, matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Definitions of `name` first (found by their definition line), then other
    lines that contain the name (these are text matches, not known callers)."""
    defines = _definition_pattern(name)
    found = [m for m in matches if type(m) is dict and m.get("kind") == "content"
             and type(m.get("path")) is str and type(m.get("line")) is int]
    first = [{**m, "basis": "definition_literal", "name": name.split(".")[-1]}
             for m in found if defines.match(str(m.get("text", "")))]
    rest = [{**m, "basis": "literal"} for m in found if not defines.match(str(m.get("text", "")))]
    return first + rest


def _inside(candidate: dict[str, Any], definition: dict[str, Any]) -> bool:
    return (candidate["path"] == definition["path"]
            and definition["line"] <= candidate["line"] <= definition.get("end_line", definition["line"]))


def _test_word(term: str) -> bool:
    return term.startswith("test")


def _docs_word(term: str) -> bool:
    return term in ("doc", "docs") or term.startswith(("docume", "docstr", "readme"))


def tests_wanted(terms: list[str]) -> bool:
    """The question itself asks about tests, so test code is what it is looking for."""
    return any(_test_word(t) for t in terms)


def docs_wanted(terms: list[str]) -> bool:
    """The question asks about documentation (docs, README, docstrings), so text is what it is looking for."""
    return any(_docs_word(t) for t in terms)


def _is_doc(candidate: dict[str, Any]) -> bool:
    return Path(candidate["path"]).suffix.lower() in repo.PROSE_SUFFIXES


def is_mention(candidate: dict[str, Any], wants_tests: bool = False, wants_docs: bool = False) -> bool:
    """A match that does not show the behaviour being implemented: the question's
    words occur only in strings, comments, docstrings or documentation files
    (evidence "text"), or in test code when the question is not about tests. Text is
    not a mention when the question asks for documentation. Literal name searches
    are not mentions (the user named the code)."""
    if candidate["basis"] not in ("definition", "line"):
        return False
    if candidate.get("evidence") == "text" or _is_doc(candidate):
        return not wants_docs
    return bool(candidate.get("test")) and not wants_tests


_GAP_REASONS = {(): "nowhere in the searched files", ("test",): "only in tests",
                ("docs",): "only in documentation", ("docs", "test"): "only in tests and documentation"}


def evidence_gaps(part: dict[str, Any]) -> list[tuple[str, str]]:
    """(word, where it occurs) for each word of a question part that is missing from
    the source code: it occurs nowhere, or only in tests or documentation that the
    question did not ask for. Missing evidence, not proof of absence. Action words
    (a behaviour is often coded without its verb) and the words that ask for tests
    or documentation are not judged."""
    terms = part.get("terms", [])
    wanted = {"source"} | ({"test"} if tests_wanted(terms) else set()) | ({"docs"} if docs_wanted(terms) else set())
    places = part.get("term_places")
    if places is None:  # an older scan result: only words found nowhere are known
        places = {t: [] if t in part.get("absent_terms", []) else ["source"] for t in terms}
    return [(t, _GAP_REASONS.get(tuple(places.get(t, [])), "outside the source code"))
            for t in terms if not repo.is_action(t) and not _test_word(t) and not _docs_word(t)
            and not set(places.get(t, [])) & wanted]


def _gap_text(gaps: list[tuple[str, str]]) -> str:
    """'sure occurs nowhere in the searched files; invoic occurs only in tests'."""
    by_reason: dict[str, list[str]] = {}
    for term, reason in gaps:
        by_reason.setdefault(reason, []).append(term)
    return "; ".join(f"{', '.join(terms)} {'occurs' if len(terms) == 1 else 'occur'} {reason}"
                     for reason, terms in by_reason.items())


def _part_candidates(part: dict[str, Any]) -> list[dict[str, Any]]:
    """Ranked definitions, then single matched lines that are not inside one of
    them; mentions (is_mention) after every implementation candidate. When the
    question asks for documentation, documentation files come first."""
    definitions = [{**d, "basis": "definition"} for d in part.get("definitions", [])]
    lines = []
    for m in part.get("matches", []):
        if any(_inside(m, d) for d in definitions):
            continue
        lines.append({**m, "basis": "line", "enclosing": part.get("enclosing", {}).get(f"{m['path']}:{m['line']}")})
    tests, docs = tests_wanted(part.get("terms", [])), docs_wanted(part.get("terms", []))
    return sorted(definitions + lines,  # stable: keeps the ranking
                  key=lambda c: (is_mention(c, tests, docs), not (docs and _is_doc(c))))


def _merge(parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Round-robin over the question's parts, so every part is represented."""
    per_part = [_part_candidates(p) for p in parts]
    gaps = [evidence_gaps(p) for p in parts]
    merged: list[dict[str, Any]] = []
    for rank in range(max((len(c) for c in per_part), default=0)):
        for index, candidates in enumerate(per_part):
            if rank >= len(candidates):
                continue
            terms = parts[index].get("terms", [])
            candidate = {**candidates[rank], "part": index,
                         "mention": is_mention(candidates[rank], tests_wanted(terms), docs_wanted(terms)),
                         # words of this part missing from the source code: this location may be
                         # related, but nothing shows it implements the whole question
                         "unsupported_terms": [t for t, _ in gaps[index]]}
            if any(c["path"] == candidate["path"] and c["line"] == candidate["line"] for c in merged):
                continue
            if candidate["basis"] == "line" and any(c["basis"] == "definition" and _inside(candidate, c)
                                                    for c in merged):
                continue
            merged.append(candidate)
    return merged


# ---------------------------------------------------------------- reading

def _read(path: str, start: int, end: int) -> list[tuple[int, str]]:
    """Lines start..end through the permission-checked reader (fixed repository,
    path validation, exclusions, no symlinks), clipped once at the end of the file."""
    try:
        snippet = repo.read_repository_snippet(path, start, end, repository=agent.existing_agent.REPOSITORY)
    except ValueError as exc:
        length = agent._FILE_LENGTH.search(str(exc))
        if length is None or not start <= int(length.group(1)) < end:
            raise
        snippet = repo.read_repository_snippet(path, start, int(length.group(1)),
                                               repository=agent.existing_agent.REPOSITORY)
    return [(row["line"], row["text"] if len(row["text"]) <= 240 else row["text"][:240] + " [LINE TRUNCATED]")
            for row in snippet["lines"]]


def _definition_rows(rows: list[tuple[int, str]]) -> tuple[list[tuple[int, str]], bool]:
    """Rows from a definition line to the end of its block by indentation: (rows,
    whether the end was found). A closing bracket at the definition's indentation
    continues a Python signature, or ends a JavaScript block (and is kept)."""
    first = rows[0][1]
    indent = len(first) - len(first.lstrip())
    python = bool(re.match(r"\s*(?:async\s+def|def|class)\s", first))
    kept = [rows[0]]
    for n, text in rows[1:]:
        stripped = text.strip()
        if stripped and len(text) - len(text.lstrip()) <= indent and not stripped.startswith(("#", "//")):
            if stripped[0] in ")]}":
                if python or stripped.endswith(("{", "(", "=>")):
                    kept.append((n, text))
                    continue
                kept.append((n, text))
                return kept, True
            return _trim_blank(kept), True
        kept.append((n, text))
    return kept, False


def _trim_blank(rows: list[tuple[int, str]]) -> list[tuple[int, str]]:
    while len(rows) > 1 and not rows[-1][1].strip():
        rows = rows[:-1]
    return rows


def _reads_needed(candidate: dict[str, Any]) -> int:
    """Snippet reads _excerpt will use: two for a long definition shown as its
    header plus a window around its best line, otherwise one."""
    if candidate["basis"] != "definition" or candidate["end_line"] - candidate["line"] + 1 <= EXCERPT_LINES:
        return 1
    return 2 if candidate.get("best_line", candidate["line"]) - candidate["line"] >= EXCERPT_LINES - 4 else 1


def _excerpt(candidate: dict[str, Any]) -> tuple[list[tuple[int | None, str]], str, int]:
    """(rows, what is not shown, reads used). A row with number None is a gap marker."""
    path, start = candidate["path"], candidate["line"]
    basis = candidate["basis"]
    if basis == "definition":
        end = candidate["end_line"]
        if end - start + 1 <= EXCERPT_LINES:
            return _read(path, start, end), "", 1
        best = candidate.get("best_line", start)
        if best - start < EXCERPT_LINES - 4:
            rows = _read(path, start, start + EXCERPT_LINES - 1)
            return rows, f"lines {rows[-1][0] + 1}–{end} of this definition are not shown", 1
        window = (max(start + 1, best - 4), min(end, best - 4 + EXCERPT_LINES - 2))
        rows = _read(path, window[0], window[1])
        header = _read(path, start, start)
        missing = [f"lines {start + 1}–{window[0] - 1}"] if window[0] > start + 1 else []
        if rows[-1][0] < end:
            missing.append(f"lines {rows[-1][0] + 1}–{end}")
        return (header + ([(None, "…")] if window[0] > start + 1 else []) + rows,
                " and ".join(missing) + " of this definition are not shown", 2)
    if basis == "definition_literal":
        rows = _read(path, start, start + EXCERPT_LINES - 1)
        if not rows or rows[0][0] != start:
            return rows, "", 1
        block, ended = _definition_rows(rows)
        if ended or len(rows) < EXCERPT_LINES:  # its end was found, or the file ended
            candidate["end_line"] = block[-1][0]
            return block, "", 1
        candidate["end_line"] = None
        return block, f"the definition continues past line {block[-1][0]} (its end was not read)", 1
    rows = _read(path, max(1, start - agent.CONTEXT_BEFORE), max(1, start - agent.CONTEXT_BEFORE) + EXCERPT_LINES - 1)
    return rows, "only this window around the matched line was read", 1


# ---------------------------------------------------------------- answer

def _code(name: str) -> str:
    return "`" + name.replace("`", "") + "`"


def _title(candidate: dict[str, Any], rows: list[tuple[int | None, str]] | None = None) -> str:
    path = candidate["path"]
    if candidate["basis"] in ("definition", "definition_literal"):
        end = candidate.get("end_line")
        if end is None:  # not established: say where it starts, not a guessed range
            span = f"from line {candidate['line']}" + ("" if rows else " (end not read)")
        else:
            span = f"lines {candidate['line']}–{end}" if end != candidate["line"] else f"line {end}"
        return f"{_code(candidate.get('name', '?'))} · {_code(path)} {span}"
    return _code(f"{path}:{candidate['line']}")


def _basis(candidate: dict[str, Any]) -> str:
    basis = candidate["basis"]
    if basis == "definition_literal":
        return f"Found by exact text search for {_code(candidate['name'])}: this is a line that defines it."
    if basis == "literal":
        return "Found by exact text search: this line contains the name (a text match, not a known call)."
    words = ", ".join(candidate.get("matched_terms", []))
    test = "Test code. " if candidate.get("test") else ""
    if basis == "definition":
        kind = "Class" if candidate.get("definition") == "class" else "Function"
        parts = [f"{test}{kind}. Question words in its source: {words}"]
        if candidate.get("name_terms"):
            parts.append(f"in its name: {', '.join(candidate['name_terms'])}")
        if candidate.get("text_terms"):
            parts.append(f"only inside strings or comments: {', '.join(candidate['text_terms'])}")
        if candidate.get("file_terms"):
            parts.append(f"only in its file's path or header: {', '.join(candidate['file_terms'])}")
        out = "; ".join(parts) + "."
    else:
        where = candidate.get("enclosing")
        inside = (f" It is inside {_code(where['name'])} ({where['definition']} starting at line {where['line']})."
                  if where else "")
        out = f"{test}Single line containing: {words}.{inside}"
    if candidate.get("mention") and (candidate.get("evidence") == "text" or _is_doc(candidate)):
        out += " **A mention, not an implementation:** these words appear here only as text."
    elif candidate.get("mention"):
        out += " **Test code, not the implementation.**"
    elif candidate.get("unsupported_terms"):
        out += (f" **Not confirmed as the implementation:** {', '.join(candidate['unsupported_terms'])} "
                "from your question is not in the searched source code.")
    return out


def _fence(path: str, rows: list[tuple[int | None, str]]) -> str:
    width = max(len(str(n)) for n, _ in rows if n is not None)
    body = "\n".join(f"{'':>{width}} | {text}" if n is None else f"{n:>{width}} | {text}" for n, text in rows)
    body = body.replace("```", "`​``")  # a source line cannot close the fence
    return f"```{_LANGUAGES.get(Path(path).suffix.lower(), '')}\n{body}\n```"


def render(question_parts: list[str], terms: list[str], excerpts: list[dict[str, Any]],
           others: list[dict[str, Any]], unmatched_parts: list[str], scan_notes: list[str],
           literal: bool = False, unconfident: bool = False, mention_parts: list[str] = (),
           gaps: list[tuple[str, str]] = (), definitions: int = 0) -> str:
    multi = len(question_parts) > 1
    if unconfident and gaps:
        out = [f"**No confident implementation identified.** Python searched the repository for the words of "
               f"your question ({', '.join(terms)}), but {_gap_text(gaps)}. That is missing evidence, not "
               "proof that this behaviour is absent: the code may describe it in other words. The closest "
               "matches are shown below so you can check them; none is confirmed to implement what you "
               "asked. **No model wrote this answer.**"]
    elif unconfident:
        out = [f"**No confident implementation identified.** Python searched the repository for the words of "
               f"your question ({', '.join(terms)}). They occur only in tests, or only inside strings, comments "
               "or documentation, in the places below. These mentions are shown so you can check them; none "
               "of them shows this behaviour being implemented, though other code may implement it in other "
               "words. **No model wrote this answer.**"]
    elif literal:
        out = [f"Python searched the repository for the exact text {_code(terms[0])} and read the source below. "
               "**No model wrote this answer.** Lines that merely contain the name are text matches, not "
               "known calls."]
        if definitions > 1:
            out[0] += (f" **{_code(terms[0])} is defined in {definitions} places;** nothing here decides "
                       "which one you meant.")
    else:
        out = [f"Python searched the repository for the words of your question ({', '.join(terms)}) and read "
               "the source below. **No model wrote this answer.** These are the strongest matches, ranked "
               "by those words (a word also matches related programming words, e.g. *blocked* matches "
               "*skip* or *exclude*); they are not confirmed to do what you asked, and how they connect "
               "is not checked."]
    for number, item in enumerate(excerpts, 1):
        candidate = item["candidate"]
        out += ["", f"#### {number}. {_title(candidate, item['rows'])}"]
        if multi and candidate.get("part") is not None:
            out.append(f"*For:* “{question_parts[candidate['part']]}”  ")
        out.append(_basis(candidate))
        out += ["", _fence(candidate["path"], item["rows"])]
        if item["missing"]:
            out.append(f"*Not shown: {item['missing']}.*")
    if others:
        out += ["", "**Other candidates** (locations only; their source was not read for this answer):"]
        for candidate in others:
            out.append(f"- {_title(candidate)} — {_basis(candidate)}")
    for part in unmatched_parts:
        out += ["", f"No source matched “{part}”."]
    if not unconfident:
        for part in mention_parts:
            out += ["", f"No confident implementation for “{part}”: only mentions (tests, strings, comments "
                        "or documentation), or words missing from the source code."]
        if gaps:
            out += ["", f"*Missing from the searched source code: {_gap_text(gaps)}.*"]
    for note in scan_notes:
        out += ["", f"*{note}*"]
    out += ["", "*To have the local model explain this code, ask “Explain …” or “How does … work?”.*"]
    return "\n".join(out)


# ---------------------------------------------------------------- entry point

def locate(question: str) -> Located:
    """Source-first answer for a location question. Raises nothing for no
    matches; PermissionError/ValueError/OSError from the guarded layer propagate
    only if the repository itself cannot be searched."""
    result = Located(NO_MATCHES)
    name = agent.explicit_identifier(question)
    candidates: list[dict[str, Any]] = []
    parts_text: list[str] = []
    unmatched: list[str] = []
    mention_parts: list[str] = []
    gaps: list[tuple[str, str]] = []
    notes: list[str] = []
    if name:
        literal = agent._literal(name)
        result.dispatcher_calls += 1
        candidates = _literal_candidates(name, literal.get("matches", []))
        result.terms = [name]
        result.truncated = bool(literal.get("truncated"))
    elif capitalised := capitalised_identifier(question):
        # A CamelCase name may be a component or class, or just a product name
        # ("TypeScript"): it answers the question only if something defines it.
        literal = agent._literal(capitalised)
        result.dispatcher_calls += 1
        found = _literal_candidates(capitalised, literal.get("matches", []))
        if any(c["basis"] == "definition_literal" for c in found):
            candidates, result.terms = found, [capitalised]
            result.truncated = bool(literal.get("truncated"))
        else:
            notes.append(f"{_code(capitalised)} was searched as an exact name, but no definition of it was "
                         "found in the searched files, so the words of your question were searched instead.")
    if not candidates:
        parts_text = agent.question_parts(question)
        if parts_text:
            scan = repo.search_question_parts(parts_text, repository=agent.existing_agent.REPOSITORY,
                                              limit=agent.SEARCH_LIMIT, synonyms=True)
            result.keyword_scans += 1
            result.terms = list(dict.fromkeys(t for p in scan["parts"] for t in p["terms"]))
            candidates = _merge(scan["parts"])
            unmatched = [p["text"] for p in scan["parts"] if not p["definitions"] and not p["matches"]]
            mention_parts = [parts_text[i] for i, p in enumerate(scan["parts"])
                             if (p["definitions"] or p["matches"])
                             and not any(c["part"] == i and not c["mention"] and not c["unsupported_terms"]
                                         for c in candidates)]
            gaps = list(dict.fromkeys(g for p in scan["parts"] if p["definitions"] or p["matches"]
                                      for g in evidence_gaps(p)))
            result.truncated = bool(scan["truncated"])
            if scan["truncated"]:
                notes.append("The scan stopped at a size limit, so not every file was searched.")
            if scan["files_skipped"]:
                notes.append(f"{scan['files_skipped']} file(s) could not be read and were skipped.")
        elif not name:
            word = agent.distinctive_word(question)
            if word:
                literal = agent._literal(word)
                result.dispatcher_calls += 1
                result.terms = [word]
                candidates = [{**m, "basis": "literal"} for m in literal.get("matches", [])
                              if type(m) is dict and m.get("kind") == "content"]
    result.candidates = candidates
    if not candidates:
        searched = ", ".join(result.terms) if result.terms else "none (too few distinctive words)"
        result.detail = " ".join(notes + [
            f"No source line or definition matched (words searched: {searched}). That shows these words are "
            "not in the searched files, not that the behaviour is absent. Try other words for the behaviour, "
            "or a name that appears in the code."])
        return result
    excerpts: list[dict[str, Any]] = []
    others: list[dict[str, Any]] = []
    for candidate in candidates:
        span = (candidate["line"], candidate.get("end_line") or candidate["line"])
        overlaps = any(e["candidate"]["path"] == candidate["path"]
                       and span[0] <= max(n for n, _ in e["rows"] if n is not None)
                       and min(n for n, _ in e["rows"] if n is not None) <= span[1] for e in excerpts)
        if len(excerpts) < MAX_EXCERPTS and result.reads + _reads_needed(candidate) <= MAX_READS and not overlaps:
            try:
                rows, missing, used = _excerpt(candidate)
            except (PermissionError, ValueError, OSError, KeyError, TypeError):
                result.reads += 1
                others.append(candidate)  # unreadable now: listed, not shown
                continue
            result.reads += used
            if rows:
                excerpts.append({"candidate": candidate, "rows": rows, "missing": missing})
                continue
        if len(others) < MAX_OTHER:
            others.append(candidate)
    literal = not result.keyword_scans
    # Confident only if some location matched a question part whose words are all in the
    # source code, through more than mentions; otherwise the evidence is missing.
    unconfident = all(c.get("mention") is True or bool(c.get("unsupported_terms")) for c in candidates)
    definitions = len({(c["path"], c["line"]) for c in candidates if c["basis"] == "definition_literal"})
    extra = {"unconfident": unconfident, "mention_parts": mention_parts, "gaps": gaps, "definitions": definitions}
    listed = others
    answer = render(parts_text, result.terms, excerpts, listed, unmatched, notes, literal, **extra)
    while len(answer) > MAX_ANSWER_CHARS and len(excerpts) > 1:  # never cut a fence: show fewer
        others.insert(0, excerpts.pop()["candidate"])
        listed = others[:MAX_OTHER]
        answer = render(parts_text, result.terms, excerpts, listed, unmatched, notes, literal, **extra)
    result.status = (NO_CONFIDENT if unconfident else LOCATED) if excerpts else NO_MATCHES
    result.answer = answer if excerpts else ""
    result.excerpts = excerpts
    result.others = list(listed) if excerpts else []
    result.detail = (f"{len(candidates)} candidate location(s); {result.keyword_scans} keyword scan(s), "
                     f"{result.dispatcher_calls} dispatcher search(es), {result.reads} snippet read(s); "
                     "no model call.")
    return result


def report(result: Located) -> dict[str, Any]:
    """The Search Codebase report shape used by the web interface and storage."""
    context = [{"kind": "retrieved_source", "path": e["candidate"]["path"], "anchor_line": e["candidate"]["line"],
                "start_line": min(n for n, _ in e["rows"] if n is not None),
                "end_line": max(n for n, _ in e["rows"] if n is not None),
                "text": "\n".join(f"{n}| {t}" if n is not None else "…" for n, t in e["rows"]),
                # Identity for "Explain this code" (excerpt_source re-checks every row above).
                **{k: e["candidate"][k] for k in ("name", "basis", "definition") if k in e["candidate"]},
                "not_shown": e["missing"]}
               for e in result.excerpts]
    keep = ("path", "line", "end_line", "kind", "text", "basis", "name", "definition", "matched_terms",
            "name_terms", "file_terms", "text_terms", "evidence", "test", "mention", "unsupported_terms",
            "setup_or_container",
            "score", "part")
    return {
        "status": result.status, "answer": result.answer, "detail": result.detail,
        "search_mode": "source_first", "terms": result.terms, "truncated": result.truncated,
        "matches": [{k: c[k] for k in keep if k in c} for c in result.candidates[:agent.SEARCH_LIMIT * 2]],
        "context": context, "citations": None, "notes": [],
        "model_calls": 0, "tool_calls": result.dispatcher_calls,
        # The "Other candidates" of the answer, in order. Their source was not read; view_location
        # can show it later, for this stored location only.
        "others": [{"n": n, **{k: c[k] for k in OTHER_FIELDS if k in c}} for n, c in enumerate(result.others, 1)],
    }


# ---------------------------------------------------------------- viewing a listed location

OTHER_FIELDS = ("path", "line", "end_line", "name", "basis", "definition", "text", "test", "mention",
                "unsupported_terms")
VIEW_OK = "SOURCE_SHOWN"
VIEW_CHANGED = "SOURCE_CHANGED"
VIEW_UNAVAILABLE = "SOURCE_UNAVAILABLE"
_VIEW_BASES = ("definition", "definition_literal", "line", "literal")


def _same_definition(line: str, name: str, path: str) -> bool:
    """The line still opens a definition of `name` (by the scanner's rule, or the literal search's)."""
    bare = name.split(".")[-1]
    start = repo._definition_start(line, Path(path).suffix.lower() in (".py", ".pyi"))
    return bool(_definition_pattern(name).match(line)) or (start is not None and start[2] == bare)


def view_location(location: dict[str, Any]) -> dict[str, Any]:
    """Current source behind one "Other candidates" location of a stored search result: one
    permission-checked read of at most EXCERPT_LINES lines (a second read only to stop at the end
    of the file). Shown only while the location still
    identifies the same code: the line it was listed at holds the same text (as scanned, first 240
    characters), and a definition still defines the same name there. A changed, moved or shortened
    file is refused; so is anything the guarded reader refuses (missing, excluded, sensitive, a
    symbolic link, outside the repository). No model call."""
    path, line, text, basis = (location.get(k) for k in ("path", "line", "text", "basis"))
    name, end_line = location.get("name"), location.get("end_line")
    if (type(path) is not str or type(line) is not int or line < 1 or type(text) is not str
            or basis not in _VIEW_BASES or (end_line is not None and (type(end_line) is not int or end_line < line))
            or (name is not None and type(name) is not str)):
        return {"status": VIEW_UNAVAILABLE, "detail": "This stored location is not valid.", "reads": 0}
    definition = basis in ("definition", "definition_literal")
    if definition:
        start = line
        end = min(end_line, line + EXCERPT_LINES - 1) if end_line else line + EXCERPT_LINES - 1
    else:
        start = max(1, line - agent.CONTEXT_BEFORE)
        end = start + EXCERPT_LINES - 1
    reads = 0

    def guarded(first: int, last: int) -> dict[str, Any]:
        nonlocal reads
        reads += 1
        return repo.read_repository_snippet(path, first, last, repository=agent.existing_agent.REPOSITORY)

    try:
        try:
            snippet = guarded(start, end)
        except ValueError as exc:  # the window passes the end of the file: read up to it (a second read)
            length = agent._FILE_LENGTH.search(str(exc))
            if length is None or not start <= int(length.group(1)) < end:
                raise
            snippet = guarded(start, int(length.group(1)))
    except PermissionError:
        return {"status": VIEW_UNAVAILABLE, "reads": reads,
                "detail": "This file can no longer be read: it is missing, excluded, a symbolic link, or "
                          "not an authorised source file."}
    except (ValueError, OSError):
        return {"status": VIEW_CHANGED, "reads": reads,
                "detail": "This file has changed since the search: it no longer reaches the listed line."}
    rows = [(r["line"], r["text"] if len(r["text"]) <= 240 else r["text"][:240] + " [LINE TRUNCATED]")
            for r in snippet["lines"]]
    anchor = next((t for n, t in rows if n == line), None)
    same = anchor is not None and anchor.removesuffix(" [LINE TRUNCATED]")[:240] == text[:240]
    if same and definition and name:
        same = _same_definition(anchor, name, path)
    if same and definition and end_line and rows[-1][0] < end:
        same = False  # the file now ends inside the listed definition
    if not same:
        return {"status": VIEW_CHANGED, "reads": reads,
                "detail": f"This file has changed since the search: line {line} no longer holds the listed "
                          "code. Ask again to search the current code."}
    if definition and end_line and end_line == rows[-1][0] + 1:
        not_shown = f"line {end_line} of this definition is not shown"
    elif definition and end_line and end_line > rows[-1][0]:
        not_shown = f"lines {rows[-1][0] + 1}–{end_line} of this definition are not shown"
    elif definition and not end_line:
        not_shown = "only the first lines of this definition were read; its end is not shown"
    elif not definition:
        not_shown = "only this window around the listed line was read"
    else:
        not_shown = ""
    return {"status": VIEW_OK, "path": path, "anchor_line": line, "start_line": rows[0][0],
            "end_line": rows[-1][0], "rows": [{"line": n, "text": t} for n, t in rows],
            "not_shown": not_shown, "reads": reads}


# ---------------------------------------------------------------- a shown excerpt, re-read

def _clip(text: str) -> str:
    return text if len(text) <= 240 else text[:240] + " [LINE TRUNCATED]"


def _stored_segments(text: Any) -> list[list[tuple[int, str]]] | None:
    """The rows of a stored excerpt ("12| text", "…" between two parts), or None if malformed:
    at most two runs of consecutive lines, at most EXCERPT_LINES rows in all."""
    if type(text) is not str:
        return None
    segments: list[list[tuple[int, str]]] = [[]]
    for raw in text.split("\n"):
        if raw == "…":
            segments.append([])
            continue
        number, sep, row = raw.partition("| ")
        if not sep or not number.isdigit():
            return None
        segments[-1].append((int(number), row))
    if (not 1 <= len(segments) <= 2 or any(not s for s in segments)
            or sum(len(s) for s in segments) > EXCERPT_LINES or segments[0][0][0] < 1
            or any(b[0] != a[0] + 1 for s in segments for a, b in zip(s, s[1:]))
            or (len(segments) == 2 and segments[1][0][0] <= segments[0][-1][0] + 1)):
        return None
    return segments


def excerpt_source(entry: dict[str, Any]) -> dict[str, Any]:
    """Current source of one excerpt shown in a stored Search Codebase answer, re-read through
    the permission-checked reader (one read per run of lines, at most two) and returned only if
    every stored row still matches the file exactly (same line numbers, same text, as shown) and a
    definition still defines the same name at its first line. Same result shape as view_location.
    Anything the guarded reader refuses (missing, excluded, sensitive, a symbolic link, outside the
    repository) is unavailable. No model call."""
    path, anchor, basis, name = (entry.get(k) for k in ("path", "anchor_line", "basis", "name"))
    not_shown = entry.get("not_shown", "")
    segments = _stored_segments(entry.get("text"))
    stored = [row for s in segments for row in s] if segments else []
    if (segments is None or type(path) is not str or basis not in _VIEW_BASES or type(anchor) is not int
            or anchor not in {n for n, _ in stored} or (name is not None and type(name) is not str)
            or type(not_shown) is not str):
        return {"status": VIEW_UNAVAILABLE, "reads": 0,
                "detail": "This excerpt was not stored with what is needed to explain it. Ask again to search."}
    reads = 0
    current: list[tuple[int, str]] = []
    try:
        for segment in segments:
            reads += 1
            snippet = repo.read_repository_snippet(path, segment[0][0], segment[-1][0],
                                                   repository=agent.existing_agent.REPOSITORY)
            current += [(r["line"], _clip(r["text"])) for r in snippet["lines"]]
    except PermissionError:
        return {"status": VIEW_UNAVAILABLE, "reads": reads,
                "detail": "This file can no longer be read: it is missing, excluded, a symbolic link, or "
                          "not an authorised source file."}
    except (ValueError, OSError):
        return {"status": VIEW_CHANGED, "reads": reads,
                "detail": "This file has changed since the search: it no longer reaches the shown lines. "
                          "Ask again to search the current code."}
    differs = next((n for (n, a), (_, b) in zip(stored, current) if a != b), None)
    if differs is None and basis in ("definition", "definition_literal") and name:
        if not _same_definition(dict(current).get(anchor, ""), name, path):
            differs = anchor
    if differs is not None or len(current) != len(stored):
        return {"status": VIEW_CHANGED, "reads": reads,
                "detail": f"This file has changed since the search: line {differs or anchor} no longer holds the shown "
                          "code. Ask again to search the current code."}
    return {"status": VIEW_OK, "path": path, "anchor_line": anchor, "start_line": current[0][0],
            "end_line": current[-1][0], "rows": [{"line": n, "text": t} for n, t in current],
            "not_shown": not_shown, "reads": reads}
