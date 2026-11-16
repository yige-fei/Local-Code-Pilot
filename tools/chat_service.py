"""Chat backend for the local web interface (no Streamlit dependency).

General chat sends bounded recent history to the same local Ollama model the
structured agent uses. Codebase mode calls structured_agent.run_session as-is:
same search, keyword fallback, source context, citation checks and limits.
Nothing here writes files, runs shell commands or contacts non-local hosts.
"""

import json
import re
from dataclasses import dataclass
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

if __package__:
    from . import code_locator
    from . import investigation
    from . import selected_code
    from . import structured_agent as agent
    from . import traceback_debug
else:
    import code_locator
    import investigation
    import selected_code
    import structured_agent as agent
    import traceback_debug

MODEL = agent.MODEL
OLLAMA_TAGS_URL = agent.OLLAMA_URL.rsplit("/api/", 1)[0] + "/api/tags"
MAX_INPUT_CHARS = 4000
MAX_DEBUG_INPUT_CHARS = traceback_debug.MAX_TRACEBACK_CHARS  # Codebase mode accepts pasted tracebacks
looks_like_traceback = traceback_debug.looks_like_traceback
MAX_REPLY_CHARS = 12000
# History sent to the model: newest messages first, within both bounds. With
# num_ctx 3072 tokens (~4 chars each), this leaves room for the reply.
HISTORY_MAX_MESSAGES = 10
HISTORY_MAX_CHARS = 6000
MAX_TRANSCRIPT_MESSAGES = 200  # kept in browser session memory only
GENERAL_SYSTEM_PROMPT = (
    "You are LocalCodePilot, a helpful assistant running locally. Answer clearly "
    "and concisely, using Markdown and fenced code blocks where useful. In this "
    "mode you cannot see the user's files or repository; do not claim to have "
    "read them."
)

Invoke = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass
class ChatReply:
    ok: bool
    content: str = ""
    error: str = ""


def describe_error(exc: BaseException) -> str:
    """Plain-language message for a failed local model request."""
    if isinstance(exc, HTTPError):
        return (f"Local Ollama returned HTTP {exc.code}. Check that the model "
                f"'{MODEL}' is pulled (`ollama list`).")
    if isinstance(exc, TimeoutError) or (
            isinstance(exc, URLError) and isinstance(exc.reason, TimeoutError)):
        return "The local model did not respond in time. Try again or ask a shorter question."
    if isinstance(exc, (URLError, ConnectionError)):
        return ("Could not reach local Ollama at 127.0.0.1:11434. Start it "
                "(`ollama serve` or the Ollama app) and try again.")
    if isinstance(exc, (ValueError, TypeError, KeyError)):
        return "Local Ollama returned a malformed response."
    return f"Unexpected local error ({type(exc).__name__})."


def build_general_messages(history: list[dict[str, Any]], user_text: str) -> list[dict[str, str]]:
    """System prompt + the most recent valid turns that fit the bounds + new message."""
    recent: list[dict[str, str]] = []
    used = len(user_text)
    for message in reversed(history):
        if (type(message) is not dict or message.get("error")
                or message.get("role") not in ("user", "assistant")
                or type(message.get("content")) is not str):
            continue
        if (len(recent) == HISTORY_MAX_MESSAGES
                or used + len(message["content"]) > HISTORY_MAX_CHARS):
            break
        recent.append({"role": message["role"], "content": message["content"]})
        used += len(message["content"])
    recent.reverse()
    while recent and recent[0]["role"] == "assistant":
        recent.pop(0)  # start the window on a user turn
    return ([{"role": "system", "content": GENERAL_SYSTEM_PROMPT}] + recent
            + [{"role": "user", "content": user_text}])


def general_payload(history: list[dict[str, Any]], user_text: str) -> dict[str, Any]:
    return {
        "model": MODEL,
        "stream": False,
        "messages": build_general_messages(history, user_text),
        "options": {"num_ctx": 3072, "num_predict": 512},
    }


def _valid_input(text: Any) -> str | None:
    if type(text) is not str or not text.strip():
        return "Please enter a message."
    if len(text) > MAX_INPUT_CHARS or "\x00" in text:
        return f"Messages are limited to {MAX_INPUT_CHARS} characters."
    return None


def general_reply(history: list[dict[str, Any]], user_text: str,
                  invoke: Invoke | None = None) -> ChatReply:
    """One non-streaming chat request; never searches the repository."""
    problem = _valid_input(user_text)
    if problem:
        return ChatReply(False, error=problem)
    try:
        response = (invoke or agent.local_ollama_invoke)(general_payload(history, user_text))
        content = agent.get_message_content(response)
    except Exception as exc:  # report, never crash the page
        return ChatReply(False, error=describe_error(exc))
    if not content.strip():
        return ChatReply(False, error="The local model returned an empty answer.")
    if len(content) > MAX_REPLY_CHARS:
        content = content[:MAX_REPLY_CHARS] + "\n\n[Answer truncated]"
    return ChatReply(True, content)


# (level, plain-language summary) for every structured-agent status.
STATUS_TEXT = {
    "ANSWER_WITH_SEARCH_EVIDENCE_NOT_FACT_CHECKED": (
        "success", "Every cited location was in the retrieved source evidence. "
                   "The explanation itself is not fact-checked."),
    "ANSWER_WITH_KEYWORD_CANDIDATES_NOT_FACT_CHECKED": (
        "warning", "Exact search found nothing; cited lines come from keyword-matched "
                   "candidates. Their relevance and the explanation are not verified."),
    "ANSWER_CITATIONS_MISSING_NOT_GROUNDED": (
        "warning", "The answer cites no source lines, so it is NOT source-grounded."),
    "ANSWER_CITATIONS_UNSUPPORTED_NOT_GROUNDED": (
        "warning", "At least one citation is missing from, ambiguous in, or not in the "
                   "retrieved evidence. The answer is NOT source-grounded."),
    "NO_MATCHES": (
        "warning", "No matching source was found, so no answer was generated."),
    agent.RECOVERED_LOCATED: (  # never green: Python chose the search, not a confirmed answer
        "warning", "The model did not propose a search, so Python searched the repository with "
                   "words from your question. Cited lines were in that evidence; their relevance "
                   "and the explanation are not verified."),
    code_locator.NO_CONFIDENT: (
        "warning", "Source-first search identified no confident implementation: a word of your question is "
                   "not in the source code (it occurs nowhere, or only in tests or documentation), or the "
                   "matches are only mentions in tests, strings or comments. They are shown for checking. "
                   "This is missing evidence, not proof that the behaviour is absent; no model was used."),
    code_locator.LOCATED: (  # never green: ranked by words, not confirmed to answer the question
        "info", "Source-first search: the code above was read from the repository and is shown "
                "with its real line numbers. Python ranked these locations by the words of your "
                "question; no model was used, and nothing here confirms that this code does what "
                "you asked or how these locations connect."),
    selected_code.EXPLAINED: (  # never green: Qwen's reading of the code is not checked
        "info", "Qwen explained only the selected source below, re-read from the repository and matched "
                "to the search result just before the request. No search was run and no other file was "
                "read; every cited line was in that source. The explanation itself is not fact-checked."),
    "SOURCE_REQUIRED": (
        "warning", "The model chose not to search, and repository questions are never "
                   "answered from memory. Try naming a function, file or error message."),
    "GENERAL_ANSWER_NOT_SOURCE_GROUNDED": (
        "warning", "General answer; no repository source was used."),
    "PROPOSAL_REJECTED": (
        "error", "The model's search proposal was invalid and was not executed."),
    "TOOL_REJECTED": ("error", "The read-only search was rejected or failed."),
    "MODEL_RESPONSE_INVALID": ("error", "The local model returned an invalid answer."),
    "INVALID_QUESTION": ("error", "The question is empty or too long."),
    investigation.LOCATED: (  # never green: prose relationships are always inference
        "info", "Every cited location was in the source evidence gathered during the "
                   "investigation. Relationships the explanation describes beyond the "
                   "located references below are the model's inference and are not fact-checked."),
    investigation.AMBIGUOUS_ENTRY: (
        "warning", "The function named in the question is defined in several places, so "
                   "the investigation did not guess. Name the file or module to choose one."),
    investigation.KEYWORD_LOCATED: (
        "warning", "The investigation started from keyword-matched candidates (exact search "
                   "found nothing). Cited lines were shown, but their relevance and the "
                   "explanation are not verified."),
    traceback_debug.LOCATED: (  # never green: causes and fixes are hypotheses
        "info", "Every source line Qwen cited was retrieved from the repository. The root "
                "cause and the fix are Qwen's hypotheses: not fact-checked, not applied, "
                "not run and not tested."),
    traceback_debug.NO_SOURCE: (
        "warning", "No source line named by the traceback could be read from the authorised "
                   "repository, so Qwen was not asked to explain it. The facts above are only "
                   "what the traceback claims."),
    traceback_debug.NOT_RECOGNISED: (
        "warning", "No Python traceback frames were recognised. Paste the whole traceback, from "
                   "'Traceback (most recent call last):' to the final exception line."),
}


def debug_reply(text: str, invoke: Invoke | None = None) -> dict[str, Any]:
    """Read-only traceback debugging (see tools/traceback_debug.py). The facts
    section is built by Python and is returned even if the model fails."""
    if type(text) is not str or not text.strip():
        problem = "Please paste a traceback."
    elif len(text) > MAX_DEBUG_INPUT_CHARS or "\x00" in text:
        problem = (f"Tracebacks are limited to {MAX_DEBUG_INPUT_CHARS} characters; paste the "
                   "last part, which holds the innermost frames and the exception.")
    else:
        problem = None
    if problem:
        return {"debug": True, "status": "INVALID_QUESTION", "level": "error",
                "summary": problem, "answer": ""}
    result = traceback_debug.debug(text, invoke or agent.local_ollama_invoke)
    if result.status == traceback_debug.MODEL_ERROR:
        level, summary = "error", (describe_error(result.model_error) + " The established "
                                   "facts above do not depend on the model.")
    else:
        level, summary = STATUS_TEXT.get(
            result.status, ("error", f"Unrecognised debugging status: {result.status}"))
    if result.notes and level in ("success", "info"):
        level = "warning"
    return {
        "debug": True,
        "status": result.status,
        "level": level,
        "summary": summary,
        "facts_text": result.facts,
        "answer": result.answer[:MAX_REPLY_CHARS],
        "causes": result.causes[:MAX_REPLY_CHARS],
        "fix": result.fix[:MAX_REPLY_CHARS],
        "sectioned": result.sectioned,
        "notes": result.notes,
        "fix_check": result.fix_check,
        "unresolved": [u[:500] for u in result.unresolved],
        "patch_requested": result.patch_requested,
        "citations": result.citations,
        "exception": result.exception,
        "frames": [{k: f.get(k) for k in ("n", "claimed_path", "line", "function", "kind",
                                          "path", "candidate", "status", "text_check")}
                   for f in result.frames],
        "tool_calls": result.tool_calls,
        "model_calls": result.model_calls,
        "detail": result.detail,
    }


def codebase_turn(text: str, investigate: bool = False, invoke: Invoke | None = None) -> dict[str, Any]:
    """Codebase-mode routing: a pasted traceback is debugged; anything else goes to
    the unchanged single-search agent or, if enabled, the multi-file investigation."""
    if looks_like_traceback(text):
        return debug_reply(text, invoke)
    return investigate_reply(text, invoke) if investigate else search_reply(text, invoke)


def investigate_reply(question: str, invoke: Invoke | None = None) -> dict[str, Any]:
    """Opt-in multi-file investigation (bounded; see tools/investigation.py)."""
    problem = _valid_input(question)
    if problem is None and len(question) > agent.MAX_QUESTION_CHARS:
        problem = f"Codebase questions are limited to {agent.MAX_QUESTION_CHARS} characters."
    if problem:
        return {"investigation": True, "status": "INVALID_QUESTION", "level": "error",
                "summary": problem, "answer": ""}
    try:
        result = investigation.investigate(question, invoke or agent.local_ollama_invoke)
    except Exception as exc:  # e.g. Ollama unreachable or timed out
        return {"investigation": True, "status": "LOCAL_OLLAMA_ERROR", "level": "error",
                "summary": describe_error(exc), "answer": ""}
    level, summary = STATUS_TEXT.get(
        result.status, ("error", f"Unrecognised investigation status: {result.status}"))
    unresolved = [link for link in result.links
                  if link["status"] in ("AMBIGUOUS_DEFINITION", "DEFINITION_NOT_FOUND")]
    unsupported_prose = [n for n in result.prose_notes if "does not appear in the evidence" in n
                         or "not in the retrieved source" in n]
    if (unresolved or unsupported_prose) and level in ("success", "info"):
        level = "warning"
    return {
        "investigation": True,
        "status": result.status,
        "level": level,
        "summary": summary,
        "answer": result.answer[:MAX_REPLY_CHARS],
        "detail": result.detail,
        "files": result.files,
        "links": result.links,
        "steps": [{**step, "context": dict(step["context"], text=investigation.context_text(
                       step["context"]["rows"])) if step.get("context") else None}
                  for step in result.steps],
        "citations": result.citations,
        "tool_calls": result.tool_calls,
        "analysis_reads": result.analysis_reads,
        "trace_text": result.trace,
        "prose_notes": result.prose_notes,
        "model_calls": result.model_calls,
    }


def _question_problem(question: str) -> str | None:
    problem = _valid_input(question)
    if problem is None and len(question) > agent.MAX_QUESTION_CHARS:
        problem = f"Codebase questions are limited to {agent.MAX_QUESTION_CHARS} characters."
    return problem


def search_reply(question: str, invoke: Invoke | None = None) -> dict[str, Any]:
    """Search Codebase: a request for an explanation ("Explain ...", "How does ...",
    "Why ...") goes to the model-written answer (codebase_reply); any other question
    is answered source-first, with retrieved code and no model call."""
    if type(question) is str and code_locator.wants_explanation(question):
        return codebase_reply(question, invoke)
    return locate_reply(question)


def locate_reply(question: str) -> dict[str, Any]:
    """Source-first code discovery (see tools/code_locator.py); never calls a model."""
    problem = _question_problem(question)
    if problem:
        return {"status": "INVALID_QUESTION", "level": "error", "summary": problem, "answer": ""}
    try:
        result = code_locator.locate(question)
    except (PermissionError, ValueError, TypeError, OSError) as exc:
        return {"status": "TOOL_REJECTED", "level": "error", "answer": "",
                "summary": STATUS_TEXT["TOOL_REJECTED"][1], "detail": str(exc)[:300]}
    level, summary = STATUS_TEXT[result.status]
    if result.status == code_locator.NO_MATCHES:
        summary = "No matching source was found."
    return {"level": level, "summary": summary, **code_locator.report(result)}


def view_location(location: Any) -> dict[str, Any]:
    """View code for one stored "Other candidates" location of a Search Codebase answer
    (code_locator.view_location: one guarded read, refused if the code changed); never calls a model."""
    if type(location) is not dict:
        return {"status": code_locator.VIEW_UNAVAILABLE, "detail": "This stored location is not valid.", "reads": 0}
    return code_locator.view_location(location)


def selected_source(kind: str, entry: Any) -> dict[str, Any]:
    """Re-read one stored selection (a shown excerpt or a listed location) through the guarded
    reader; SOURCE_SHOWN only if it still matches the stored search result. Never calls a model."""
    if type(entry) is not dict or kind not in ("excerpt", "location"):
        return {"status": code_locator.VIEW_UNAVAILABLE, "detail": "This stored selection is not valid.", "reads": 0}
    return code_locator.excerpt_source(entry) if kind == "excerpt" else code_locator.view_location(entry)


def explain_selected(selection: dict[str, Any], source: dict[str, Any], invoke: Invoke | None = None) -> dict[str, Any]:
    """Explain Selected Code (tools/selected_code.py): one model call on the re-read source only;
    no repository search, no tool choice, no other file. Refused without a call unless the source
    was just shown (SOURCE_SHOWN)."""
    base = {"explain_selected": True, "search_calls": 0, "tool_calls": 0, "reads": source.get("reads", 0)}
    if source.get("status") != code_locator.VIEW_OK:
        return {**base, "status": source.get("status") or code_locator.VIEW_UNAVAILABLE, "level": "warning",
                "summary": source.get("detail") or "This code cannot be shown.", "answer": "", "model_calls": 0}
    shown = {"path": source["path"], "anchor_line": source["anchor_line"], "start_line": source["start_line"],
             "end_line": source["end_line"], "not_shown": source.get("not_shown", ""),
             "complete": selected_code.is_complete(selection, source)}
    base["selection"] = {**{k: selection.get(k) for k in ("message_id", "kind", "n", "name", "basis", "definition")},
                         **shown}
    try:
        result = selected_code.explain(selection, source, invoke or agent.local_ollama_invoke)
    except Exception as exc:  # e.g. Ollama unreachable or timed out
        return {**base, "status": "LOCAL_OLLAMA_ERROR", "level": "error", "summary": describe_error(exc)
                + " Click Explain this code again to retry.", "answer": "", "model_calls": 1}
    level, summary = STATUS_TEXT.get(result["status"], ("error", f"Unrecognised status: {result['status']}"))
    if result["notes"] and level in ("success", "info"):
        level = "warning"
    return {**base, "status": result["status"], "level": level, "summary": summary,
            "answer": result["answer"][:MAX_REPLY_CHARS], "context": result["evidence"]["context"],
            "citations": result["citations"], "notes": result["notes"], "model_calls": 1,
            "detail": (f"Selected code: {shown['path']} lines {shown['start_line']}–{shown['end_line']}; "
                       f"{base['reads']} guarded read(s) of the current file just before the request; "
                       "1 model call with no tools; no repository search. " + result["detail"]).strip()}


def codebase_reply(question: str, invoke: Invoke | None = None) -> dict[str, Any]:
    """Run the existing structured agent once; each question is independent."""
    problem = _valid_input(question)
    if problem is None and len(question) > agent.MAX_QUESTION_CHARS:
        problem = f"Codebase questions are limited to {agent.MAX_QUESTION_CHARS} characters."
    if problem:
        return {"status": "INVALID_QUESTION", "level": "error", "summary": problem,
                "answer": ""}
    try:
        result = agent.run_session(question, invoke or agent.local_ollama_invoke,
                                   require_source=True, recover=True)
    except Exception as exc:  # e.g. Ollama unreachable or timed out
        return {"status": "LOCAL_OLLAMA_ERROR", "level": "error",
                "summary": describe_error(exc), "answer": ""}
    level, summary = STATUS_TEXT.get(
        result.status, ("error", f"Unrecognised agent status: {result.status}"))
    evidence = result.evidence or {}
    notes = list(result.notes)
    if str(evidence.get("search_mode", "")).startswith("recovered") and result.status != agent.RECOVERED_LOCATED:
        notes.insert(0, "The model did not choose this search; Python searched with words from your "
                        "question. The results are candidates, not confirmed relationships.")
    if notes and level in ("success", "info"):
        level = "warning"  # e.g. code in the answer that is not in the retrieved source
    return {
        "status": result.status,
        "level": level,
        "summary": summary,
        "answer": result.answer[:MAX_REPLY_CHARS],
        "detail": result.detail,
        "query": (result.proposal or {}).get("query", ""),
        "search_mode": evidence.get("search_mode", "exact") if result.evidence else None,
        "terms": evidence.get("terms"),
        "truncated": bool(evidence.get("truncated", False)),
        "matches": [m for m in evidence.get("matches", []) if type(m) is dict],
        "context": [c for c in evidence.get("context", []) if type(c) is dict],
        "citations": result.citations,
        "notes": notes,
    }


def check_ollama(opener: Any = None, timeout: float = 3.0) -> dict[str, Any]:
    """Ask the fixed local Ollama endpoint which models it has (no proxies)."""
    opener = opener or build_opener(ProxyHandler({}))
    try:
        with opener.open(Request(OLLAMA_TAGS_URL, method="GET"), timeout=timeout) as response:
            data = json.load(response)
        names = [m.get("name") for m in data.get("models", []) if type(m) is dict]
    except Exception as exc:
        return {"ok": False, "detail": describe_error(exc)}
    if MODEL not in names:
        return {"ok": False, "detail": f"Ollama is running, but '{MODEL}' is not pulled."}
    return {"ok": True, "detail": "Connected to local Ollama; model available."}


def trim_transcript(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bound what the page keeps in session memory (never written to disk)."""
    return messages[-MAX_TRANSCRIPT_MESSAGES:]


_FENCE = re.compile(r"(```.*?```)", re.DOTALL)


def safe_markdown(text: str) -> str:
    """Neutralise Markdown images outside code fences, so untrusted model text
    cannot make the browser fetch a remote URL. (Streamlit already escapes HTML.)"""
    parts = _FENCE.split(text)
    return "".join(part if i % 2 else part.replace("![", "!\\[")
                   for i, part in enumerate(parts))


def language_for(path: str) -> str:
    """Syntax-highlighting hint for st.code; display only."""
    suffix = path.rsplit(".", 1)[-1].lower() if "." in path else ""
    return {"py": "python", "js": "javascript", "ts": "typescript", "md": "markdown",
            "json": "json", "toml": "toml", "yaml": "yaml", "yml": "yaml",
            "sh": "bash", "html": "html", "css": "css", "sql": "sql"}.get(suffix, "text")
