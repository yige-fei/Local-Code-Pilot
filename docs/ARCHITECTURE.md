# Architecture: LocalCodePilot, langchain-harness-lab and SamToolkit

This document describes how the three repositories work together in AI Agent mode, as of this release.
It covers only what is implemented.

| Repository | Role | Runs as |
|---|---|---|
| [Local-Code-Pilot](https://github.com/yige-fei/Local-Code-Pilot) | Web interface and localhost API. Its own coding functions do not use the agent. | `python -m server` (Starlette/uvicorn on 127.0.0.1:8765), its own `.venv` |
| [langchain-harness-lab](https://github.com/yige-fei/langchain-harness-lab) | Supervisor, LangGraph agent, validator, approvals, Wikipedia worker | Child processes of LocalCodePilot, its own `.venv` |
| [sam-toolkit-mcp](https://github.com/yige-fei/sam-toolkit-mcp) | Read-only file tools (`inspect_python`, `inspect_csv`) behind an MCP stdio server | Child process of the agent, its own `.venv` |

The repositories never import each other's code. They are linked only by a fixed sibling layout and
by processes they start.

## Default layout

```
~/LocalCodePilot/                                   LocalCodePilot (its own .venv, web/dist built)
~/MCP-Toolbox/langchain-harness-lab/.venv/          harness environment (python.org Python 3.12)
~/MCP-Toolbox/langchain-harness-lab/supervisor_5b.py
~/MCP-Toolbox/sam-toolkit-mcp/.venv/                SamToolkit environment (python.org Python 3.12)
~/MCP-Toolbox/sam-toolkit-mcp/examples/             the only workspace the agent's file tools can read
/Library/Frameworks/Python.framework/Versions/3.12  the only interpreter location the sandboxes allow
```

LocalCodePilot derives its own root from the source files. The owner can set
`LCP_TOOLBOX_ROOT` at server startup. The bridge selects a fixed supervisor path under
that parent. The supervisor and sandboxed agent derive the sibling paths from the
Harness checkout using `runtime_paths.py`. Neither child inherits the root setting.
The MCP transport explicitly sets `SAM_TOOLKIT_WORKSPACE` to the sibling's `examples/`.
File reads are limited by application code. The sandbox profiles leave general reads available.

## Processes and trust boundaries

```
Browser (http://127.0.0.1:8765, same-origin page)
  |  plain HTTP over loopback; agent writes need Origin + X-LCP-Agent + session cookie (+ one-time token)
  v
LocalCodePilot server  (no sandbox; your user)
  server/api.py          /api/agent/* routes
  server/agent_bridge.py starts the supervisor with a fixed argv, no shell, a minimal env, and two pipes:
  |   control pipe  -> one decision line ("approve <CODE>" / deny)
  |   events pipe   <- bounded JSON lines (started, card, approval, search, agent_report, result)
  v
supervisor_5b.py  (no sandbox; your user; standard library only; never opens a network connection)
  |  shows and re-checks every approval card; accepts one decision, once
  |  broker pipes (broker_protocol.py) <-> agent
  |
  |- agent_5b.py        sandbox-exec: network to localhost:11434 (Ollama) only;
  |   LangGraph graph    file writes: results/agent_runs_5b.jsonl only; exec: python.org Python + the two venvs
  |   '- sam-toolkit-mcp server.py over MCP stdio (SamToolkit's .venv; inherits the same sandbox;
  |        SAM_TOOLKIT_WORKSPACE=examples/; only inspect_python and inspect_csv)
  |
  '- search_lab/wiki_worker.py   sandbox-exec: HTTPS (443) + system DNS socket only; no file writes;
                                 started once per approved search -> en.wikipedia.org MediaWiki Action API
```

Why there are two sandboxes side by side: a macOS sandboxed process passes its sandbox to every child
and cannot apply a new one. A search worker started by the localhost-only agent could therefore never
reach Wikipedia, and giving the agent HTTPS would weaken it. So the unsandboxed supervisor starts both
(measured in `search_lab/isolation_check.py`).

## One request, step by step

1. **Start.** The browser posts the request to `/api/agent/runs`. The bridge checks file permissions on
   the harness, then disk space (12 GiB free) and memory pressure, and that no other agent run or local
   model answer is in progress. It then starts the supervisor and returns
   a run ID and a one-time token. The token is held in memory only. The session cookie is HttpOnly and
   SameSite=Strict.
2. **Decide.** Inside its sandbox, the agent asks Qwen2.5-Coder 3B (Ollama, temperature 0, fixed seed)
   for one structured decision: `inspect_python`, `inspect_csv`, `wiki_search`, `answer` or `ask`.
3. **Validate.** `decision_validator_v3.py` approves a proposal for *human review* only, or rejects it.
   When nothing should run, `clarification.py` supplies a fixed explanation.
4. **Card.** The approval code is the first 8 hex digits of a SHA-256 digest. The digest covers the
   thread ID, a random proposal ID, the tool, its arguments, the workspace and any search
   specification. The supervisor re-checks the card and emits it as an event. The bridge recomputes the
   digest independently before the browser is shown the card.
5. **Approve.** You type the code. The browser posts the decision with the token, digest and code. The
   bridge writes one line to the control pipe. The supervisor approves only `approve <CODE>` for the
   card it showed. Deny, cancel, expiry (240 s in the bridge, 300 s in the supervisor), a malformed
   event or a shutdown all run nothing.
6. **Execute once.**
   - A file check runs as one MCP call from the agent to SamToolkit.
   - A search runs once in the worker, and only if it matches an approval the supervisor collected
     itself.
   - A file approval never authorises a search.
7. **Answer and clean up.**
   - The answer and a trace are sent back as events. The trace separates supervisor-verified steps
     from agent-reported ones.
   - The bridge stores the labelled answer in the local SQLite chat history.
   - On every exit path, the supervisor stops the agent's whole process tree (including the MCP server)
     and any worker.

## Where data is stored

| Data | Location | Published? |
|---|---|---|
| Chat history, including agent answers and traces | `~/Library/Application Support/LocalCodePilot/chats.sqlite3` (mode 600) | Never; `*.sqlite3` is ignored |
| Agent session tokens and cookies | LocalCodePilot server memory | Never written to disk |
| Supervisor and agent run logs (requests, model output, approval codes, disk/memory readings) | `~/MCP-Toolbox/langchain-harness-lab/results/` | Never; `results/*` is ignored |
| Wikipedia rate-limit state | `langchain-harness-lab/results/wiki_rate_state.json` | Never |

## What the tests cover

| Suite | Covers | Uses |
|---|---|---|
| LocalCodePilot `tests/` (264) | API, storage, search, traceback, investigation and agent bridge (`test_agent_bridge.py`) | fake models; `tests/fake_supervisor.py` instead of the harness |
| LocalCodePilot `web/e2e/*.mjs` (42 + 12 + 15 + 70 checks; one `ui-check` focus check is intermittent, see README) | Real interface in Chrome, including approval cards, refresh, other tabs, cancel, hostile text, restart, low disk | `tests/ui_fake_server.py` and `tests/fake_supervisor.py` |
| Harness `tests/` (267, 4 skipped) | Validators, graph, supervisor control pipe and process lifecycle, sandbox isolation, grounding, clarification | fakes; real child processes and sandboxes; sockets blocked |
| SamToolkit `tests/` (80) + `smoke_test.py` | Library, error contract, typed MCP outputs, locked web search, real stdio MCP | mocked HTTP |

No suite runs the real model. The last measured real-model results are the harness's Phase 6D evaluation,
which stops at the approval card.

## Not implemented

- Arbitrary workspace selection, or platforms other than macOS.
- Running more than one tool per request, multi-step plans, or file writes.
- The agent reading LocalCodePilot's own repository.
- General web search. SamToolkit's `web_search` is locked and is not registered in the harness.
