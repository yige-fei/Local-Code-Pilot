"""LocalCodePilot local web chat (Streamlit V1).

Launch from the project root (binds to 127.0.0.1 only, usage stats off):
    .venv/bin/streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false

Conversations live only in this browser session's memory; nothing is saved.
"""

import streamlit as st

from tools import chat_service as chat

GENERAL, CODEBASE = "General chat", "Codebase assistant"
LEVEL_BOX = {"success": st.success, "info": st.info, "warning": st.warning, "error": st.error}

st.set_page_config(page_title="LocalCodePilot", page_icon="💬", layout="centered")

if "chats" not in st.session_state:
    st.session_state.chats = {GENERAL: [], CODEBASE: []}
if "ollama" not in st.session_state:
    st.session_state.ollama = chat.check_ollama()

# ---------------- Sidebar ----------------
with st.sidebar:
    st.title("LocalCodePilot")
    mode = st.radio("Mode", (GENERAL, CODEBASE), help=(
        "General chat: free conversation with the local model; no repository access.\n\n"
        "Codebase assistant: read-only search of the LocalCodePilot repository."))
    left, right = st.columns(2)
    if left.button("New chat", help="Clear both modes"):
        st.session_state.chats = {GENERAL: [], CODEBASE: []}
        st.rerun()
    if right.button("Clear chat", help=f"Clear {mode} only"):
        st.session_state.chats[mode] = []
        st.rerun()
    investigate = mode == CODEBASE and st.checkbox(
        "Multi-file investigation", key="investigate",
        help="Follow up to 3 bounded, read-only searches across files to explain how "
             "components connect. Slower: up to 4 model calls per question.")

    st.divider()
    st.caption("Model")
    st.code(chat.MODEL, language="text")
    status = st.session_state.ollama
    (st.success if status["ok"] else st.error)(status["detail"])
    if st.button("Check connection"):
        st.session_state.ollama = chat.check_ollama()
        st.rerun()

    st.divider()
    st.caption(
        "Runs locally via Ollama at 127.0.0.1. Answers are not streamed. "
        "Chat history is kept only in this browser session and is never saved.")


# ---------------- Rendering ----------------
def render_codebase_report(report: dict) -> None:
    if report.get("answer"):
        st.markdown(chat.safe_markdown(report["answer"]))
    for note in report.get("notes") or []:
        st.warning(note)
    LEVEL_BOX.get(report.get("level"), st.error)(report.get("summary", ""))
    st.caption(f"Status: `{report.get('status')}` · Location checks confirm that cited "
               "lines were in the evidence shown to the model; they do not verify the explanation.")
    if not (report.get("matches") or report.get("citations") or report.get("detail")):
        return
    with st.expander("Source evidence & diagnostics"):
        if report.get("query"):
            st.markdown(f"**Model's search query:** `{report['query']}`")
        if report.get("search_mode") == "keyword_fallback":
            st.warning("Exact search found nothing. These are KEYWORD CANDIDATES, "
                       f"not confirmed answers. Terms: {', '.join(report.get('terms') or [])}")
        if report.get("matches"):
            st.markdown(f"**Search matches** ({len(report['matches'])}"
                        f"{', more not shown' if report.get('truncated') else ''})")
            st.code("\n".join(f"{m.get('path')}:{m.get('line')}  {m.get('text', '')}"
                              for m in report["matches"]), language="text")
        for item in report.get("context", []):
            st.markdown(f"**Surrounding context (not proof):** `{item.get('path')}` "
                        f"lines {item.get('start_line')}–{item.get('end_line')}, "
                        f"around match line {item.get('anchor_line')}")
            st.code(str(item.get("text", "")), language=chat.language_for(str(item.get("path", ""))))
        if report.get("citations") is not None:
            st.markdown("**Citation location checks**")
            if not report["citations"]:
                st.write("No source citations found in the answer.")
            for citation in report["citations"]:
                st.code(f"{citation.get('status')}: {citation.get('citation')}", language="text")
        if report.get("detail"):
            st.markdown(f"**Detail:** {report['detail']}")


def render_investigation_report(report: dict) -> None:
    if report.get("trace_text"):  # Python's findings first; plain text, never Qwen's version
        st.markdown("**Static call trace** (established by Python from the source; "
                    "shows structure, not runtime execution)")
        st.code(report["trace_text"], language="text")
    if report.get("answer"):
        st.markdown("**Qwen's interpretation** (not independently fact-checked)")
        st.markdown(chat.safe_markdown(report["answer"]))
        for note in report.get("prose_notes") or []:
            st.warning(note)
    LEVEL_BOX.get(report.get("level"), st.error)(report.get("summary", ""))
    st.caption(f"Status: `{report.get('status')}` · Multi-file investigation · "
               f"{report.get('tool_calls', 0)} read-only tool calls, "
               f"{report.get('model_calls', 0)} model calls")
    if report.get("files"):
        st.markdown("**Files inspected:** " + ", ".join(f"`{f}`" for f in report["files"]))
    with st.expander("Investigation steps & evidence"):
        for step in report.get("steps") or []:
            origin = f" (from {step['from']})" if step.get("from") else ""
            verb = "follow call to" if step.get("action") == "follow_call" else "search"
            st.markdown(f"**Step {step['step']}: {verb} `{step.get('query') or '—'}`**{origin} · "
                        f"{step.get('origin', '')} · `{step.get('status')}`")
            if step.get("detail"):
                st.warning(step["detail"])
            if step.get("search_mode") == "keyword_fallback":
                st.warning("Exact search found nothing. KEYWORD CANDIDATES, not confirmed answers.")
            if step.get("matches"):
                st.code("\n".join(f"{m['path']}:{m['line']}  {m['text']}" for m in step["matches"]),
                        language="text")
            if step.get("sites"):
                st.code("\n".join(f"{s['path']}:{s['line']}  {s['text']}" for s in step["sites"]),
                        language="text")
            context = step.get("context")
            if context:
                st.caption(f"Surrounding context (not proof): {context['path']} lines "
                           f"{context['start_line']}–{context['end_line']}")
                st.code(context["text"], language=chat.language_for(context["path"]))
            analysis = step.get("analysis")
            if analysis:
                st.caption(f"Calls in {analysis['name']} found by Python's ast (static, not runtime proof)")
                st.code("\n".join(
                    f"line {c['line']}: {c['expr']}() -> "
                    + (f"{c['target']['path']}:{c['target']['line']}" if c.get("target") else
                       f"{c['status'].lower()}: {c['reason']}")
                    for c in analysis.get("calls", [])), language="text")
        if report.get("citations") is not None:
            st.markdown("**Citation location checks**")
            if not report["citations"]:
                st.write("No source citations found in the answer.")
            for citation in report["citations"]:
                st.code(f"{citation.get('status')}: {citation.get('citation')}", language="text")
        if report.get("detail"):
            st.markdown(f"**Detail:** {report['detail']}")


def render_debug_report(report: dict) -> None:
    if report.get("facts_text"):  # Python's findings first; never rewritten by Qwen
        st.markdown("**A. Established facts** (parsed by Python from the pasted traceback; "
                    "only lines under *Source retrieved* were read from the repository)")
        st.code(report["facts_text"], language="text")
    if report.get("causes") or report.get("unresolved"):
        st.markdown("**B. Root cause** (Qwen's explanation, not independently fact-checked; a "
                    "located citation means the line was read, not that the explanation is right)")
        st.markdown(chat.safe_markdown(report.get("causes") or "(no explanation given)"))
    if report.get("unresolved"):
        st.markdown("**Unresolved** (what Qwen says the facts do not show)")
        st.markdown(chat.safe_markdown("\n".join(f"- {u}" for u in report["unresolved"])))
    if report.get("fix"):
        st.markdown("**C. Suggested fix** (Qwen's suggestion: not applied, not run, not tested)")
        st.markdown(chat.safe_markdown(report["fix"]))
    if report.get("fix_check"):
        st.caption(f"Patch check: {report['fix_check']}")
    for note in report.get("notes") or []:
        st.warning(note)
    LEVEL_BOX.get(report.get("level"), st.error)(report.get("summary", ""))
    st.caption(f"Status: `{report.get('status')}` · Traceback debugging · "
               f"{report.get('tool_calls', 0)} read-only source reads, "
               f"{report.get('model_calls', 0)} model call(s) · nothing is executed or edited")
    if report.get("citations") is not None or report.get("detail"):
        with st.expander("Citation location checks"):
            for citation in report.get("citations") or []:
                st.code(f"{citation.get('status')}: {citation.get('citation')}", language="text")
            if report.get("citations") == []:
                st.write("No source citations found in the answer.")
            if report.get("detail"):
                st.markdown(f"**Detail:** {report['detail']}")


def render(message: dict) -> None:
    with st.chat_message(message["role"]):
        if message["role"] == "user" and chat.looks_like_traceback(message.get("content")):
            st.code(message["content"], language="text")  # keep traceback layout intact
        elif message.get("report", {}).get("debug"):
            render_debug_report(message["report"])
        elif message.get("report", {}).get("investigation"):
            render_investigation_report(message["report"])
        elif message.get("report") is not None:
            render_codebase_report(message["report"])
        elif message.get("error"):
            st.error(message["content"])
        else:
            st.markdown(chat.safe_markdown(message["content"]))


# ---------------- Conversation ----------------
st.header(mode)
if mode == GENERAL:
    st.caption("Free conversation with the local model. Recent messages are sent as "
               "context; the repository is never searched in this mode.")
else:
    st.caption("Read-only answers about the LocalCodePilot repository, with source evidence. "
               "Each question is answered independently: follow-ups do not see earlier messages. "
               "Paste a Python traceback (Shift+Enter for new lines) to get a debugging report."
               + (" Multi-file investigation is ON." if investigate else ""))

messages = st.session_state.chats[mode]
for message in messages:
    render(message)

placeholder = ("Message LocalCodePilot…" if mode == GENERAL
               else "Ask about this codebase, or paste a Python traceback…")
prompt = st.chat_input(placeholder, max_chars=(chat.MAX_INPUT_CHARS if mode == GENERAL
                                               else chat.MAX_DEBUG_INPUT_CHARS))
if prompt:
    history = list(messages)
    user_message = {"role": "user", "content": prompt}
    messages.append(user_message)
    render(user_message)
    with st.chat_message("assistant"):
        with st.spinner("Waiting for the local model…"):
            if mode == GENERAL:
                reply = chat.general_reply(history, prompt)
                answer = ({"role": "assistant", "content": reply.content} if reply.ok
                          else {"role": "assistant", "content": reply.error, "error": True})
            else:
                report = chat.codebase_turn(prompt, investigate)
                answer = {"role": "assistant", "content": "", "report": report}
    messages.append(answer)
    st.session_state.chats[mode] = chat.trim_transcript(messages)
    st.rerun()  # redraw the whole conversation, including the new reply
