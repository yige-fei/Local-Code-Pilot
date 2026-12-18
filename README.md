# LocalCodePilot

Local-first AI coding assistant for Apple Silicon. It runs a local Qwen2.5-Coder 3B model through
Ollama. Repository search targets this checkout. Supervised agent tools use a separate examples workspace.

**Experimental portfolio snapshot · R1.4. Full functional acceptance is withheld.**
Browser tests used a fake supervisor. The separate live evaluation ran through the Harness directly.
See the [case study, test results, limitations and troubleshooting guide](EVIDENCE.md).

## Implemented

- **Local inference** with Qwen2.5-Coder 3B via Ollama on `127.0.0.1:11434`. No cloud model is used.
- **React web interface (V2)** with a localhost-only API and persistent local chat history (SQLite). It
  offers General chat, Search codebase (source-first, with View code and Explain this code), Multi-file
  investigation, and Debug traceback.
- **Streamlit interface (V1)**, kept as a fallback.
- **Read-only repository inspection** with citation-location checks. A fixed benchmark is in
  `evals/benchmark_v1.json`, with fixture checks.
- **AI Agent mode**: a supervised LangGraph agent from
  [langchain-harness-lab](https://github.com/yige-fei/langchain-harness-lab). It can propose one
  [SamToolkit](https://github.com/yige-fei/sam-toolkit-mcp) MCP file check or one Wikipedia search per
  request, and only runs it after your approval. See [AI Agent mode](#ai-agent-mode).

## Not implemented

- Streamed answers.
- File editing, applying patches, or running code. Patches are only ever proposed as text.
- An agent that makes more than one tool call per request, or that reads files other than SamToolkit's
  `examples/` workspace.
- Live general web search. The agent's only online source is Wikipedia, after approval.
  SamToolkit's own `web_search` stays locked.
- Platforms other than macOS.

## Required layout and requirements (this release)

LocalCodePilot searches its own source checkout. The commands below use `~/LocalCodePilot`.
Only AI Agent mode requires these siblings under the same trusted parent (default `~/MCP-Toolbox`):

- `langchain-harness-lab/` with its own `.venv` and `supervisor_5b.py`
- `sam-toolkit-mcp/` with its own `.venv`, `server.py` and fixed `examples/` workspace

For another parent, set `LCP_TOOLBOX_ROOT="/absolute/Tool Box"` in the owner's server
environment before startup. Use a canonical directory without symlinks, double quotes,
backslashes or control characters. Never point it at untrusted code. The supervisor runs
as the local user. Restart after changing the setting.

Requirements:

- macOS on Apple Silicon.
- Python 3.12. Tested with 3.12.6. The harness for AI Agent mode needs the python.org installer build;
  see its README.
- Node.js `^20.19.0 || >=22.12.0`. Tested with Node 26.0.0 and npm 11.12.1. Optional WASM bindings have narrower engine ranges.
- [Ollama](https://ollama.com) with `hf.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF:Q4_K_M` (about 2.1 GB).
  R1.3 used Ollama 0.40.24. See [Licences](#licences).
- Google Chrome, only for the browser checks.

## Setup from a fresh clone

On 2026-12-18 we tested a fresh local Git clone and a new, isolated virtual environment
on the existing Apple Silicon Mac (macOS 14.4.1, python.org Python 3.12.6, pip 24.2).
The toolbox parent was named `Tool Box`. Use this revision of the repository in a new
directory. The public default branch may differ. Use public PyPI and no extra indexes.
R1.1B verified installation on this one Mac. Later runs exercised real sandbox profiles and
part of the agent workflow. Independent clean-machine and cross-platform verification remain open.

To reproduce the checkout from a local repository containing this revision, set
`SOURCE` to its path, `REV` to the approved commit and `DEST` to a new checkout
path. Use the fixed sibling directory names for the agent components.

```bash
git clone --no-local --no-checkout "$SOURCE" "$DEST"
git -C "$DEST" switch --detach "$REV"
cd "$DEST"
```

From the checkout root, with a fresh `web/node_modules` location and the public npm registry:

```bash
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 -I -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.lock.txt
.venv/bin/python -m pip check
(cd web && npm ci --ignore-scripts --no-audit --no-fund && npm run typecheck && npm run build)
```

The lock includes the Starlette and Uvicorn server, HTTPX for tests and seven transitive
dependencies. Streamlit and the early LangChain scripts are optional. The frontend
uses the committed npm lock, including TypeScript, Vite and Playwright Core for development.
All ten Python versions matched, pip check passed, and four installation tests passed.
The API and search modules imported with no agent installation. No model is needed for
the build. Provision the listed Ollama model separately for inference.

For AI Agent mode, first set up SamToolkit, then the harness, at the paths above (see their READMEs).
Missing agent dependencies leave ordinary chat and source search available.

## Verify

Run from this checkout with the web build present. The unit and browser checks use model substitutes.
The R1.2 results were 269/269 Python tests in each layout, 11/11 fixtures and 142/142 distinct browser checks.

```bash
.venv/bin/python -B -m unittest discover -s tests
.venv/bin/python -B tools/benchmark_agent.py --check-fixtures
(cd web && npm run typecheck && node --test --test-concurrency=1 e2e/agent-directory.test.mjs e2e/focus.test.mjs)
```

For Chrome checks, use disposable directories. The agent test starts a fake supervisor and its own
server on port 8797. Use a new, nonexistent agent data directory each time.

```bash
(cd web && node e2e/agent-check.mjs ../.venv/bin/python "/tmp/lcp-agent-$(uuidgen)" "$(mktemp -d)")
```

For the other suites, set `DATA=$(mktemp -d)` and `SHOTS=$(mktemp -d)` at the project root.
Start the following server in a second terminal with DATA set to the same absolute path.

```bash
.venv/bin/python -B tests/ui_fake_server.py --data-dir "$DATA" --port 8799
```

Run each command from the project root. Restart the fake server with the same DATA before the
restart check. Stop it and use a fresh DATA directory for each of View and Explain.

```bash
(cd web && node e2e/ui-check.mjs http://127.0.0.1:8799 "$SHOTS" "$DATA" main)
(cd web && node e2e/ui-check.mjs http://127.0.0.1:8799 "$SHOTS" "$DATA" restart)
(cd web && node e2e/view-code-check.mjs http://127.0.0.1:8799 "$SHOTS" "$DATA" ..)
(cd web && node e2e/explain-code-check.mjs http://127.0.0.1:8799 "$SHOTS" "$DATA")
```

The historical 41/42 UI failure came from sampling focus immediately after Escape. The corrected
check waits up to one second for the specific trigger. A synthetic wrong-focus case verifies the failure path.

## Local web chat (V1)

One-time install into the project venv (not installed by default):

    .venv/bin/python -m pip install streamlit==1.67.0

Launch from the project root (Ollama must be running), then open http://127.0.0.1:8501

    .venv/bin/streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false

- General chat: free conversation with the local Qwen model; recent turns are sent as context.
- Codebase assistant: the read-only structured agent (search, keyword fallback, source
  context, citation-location checks). Each question is answered independently.
- Nothing is saved to disk; answers are not streamed; location checks are not fact checks.
- Multi-file investigation (Codebase assistant → sidebar checkbox): up to 3 bounded, read-only
  searches that follow identifiers found in the shown code. Located references are text
  matches; the explanation of how components relate is the model's inference.
- Traceback debugging (Codebase assistant): paste a Python traceback, optionally with a question
  on the first line (Shift+Enter for new lines; up to 12,000 characters). It is detected
  automatically. The reply has three parts:
  A. Established facts: exception, frames and the source lines actually read from this
     repository, built by Python. Standard-library, installed-package and outside paths are
     listed as traceback claims and never read; `..`, hidden, sensitive, `evals/` and symlinked
     paths are refused. A path from another checkout that matches a repository file only by
     its trailing path is labelled a candidate, not the file that ran.
  B. Root cause: Qwen's single best-supported explanation, citing the lines read, or
     "Insufficient evidence"; anything the facts cannot show is listed as Unresolved.
  C. Suggested fix: a short recommendation, or the next check to make. Code is only
     proposed when you ask for a patch or diff in your question. It is never applied, run
     or tested; a patch check only confirms that the lines it removes were among the lines read.
  Only the authorised repository is read, so tracebacks from other projects show facts only.

## Web interface (V2: React + local API)

A chat interface with persistent local history. The Streamlit app above still works as a fallback.

One-time setup (Node.js `^20.19.0 || >=22.12.0`; packages install into `web/node_modules` only):

    cd web && npm ci --ignore-scripts --no-audit --no-fund && npm run build && cd ..

Launch (Ollama must be running), then open http://127.0.0.1:8765

    .venv/bin/python -B -m server

- Functions (the `+` button in the composer): General chat, Search codebase, Multi-file
  investigation, Debug traceback. They call the same Python functions as the Streamlit app
  (`tools/chat_service.py`).
- Search codebase is source-first: a location question ("Where is …?", "Which function …?")
  is answered by Python, without a model, with the best-matching definitions and their real
  source and line numbers (`tools/code_locator.py`). Code that only mentions the question's words
  (in strings, comments, tests or documentation) is labelled as a mention and ranked last. If
  nothing else matches, or a word of the question is not in the source code (it occurs nowhere,
  or only in tests or documentation), the answer says no confident implementation was identified:
  missing evidence, not proof that the behaviour is absent. A CamelCase name such as
  `ConversationRow` is searched as an exact name when the question has no other code name.
  The "Other candidates" listed without source have a **View code** button: the server re-reads
  that stored location (ids only, never a path from the browser; at most 20 lines through the
  guarded reader) and refuses it if the code has changed since the search or can no longer be read.
  **Explain this code** (beside each excerpt the answer shows, and beside code opened with View code)
  re-reads that stored selection the same way and, only if it still matches, asks Qwen once to
  explain exactly those lines (`tools/selected_code.py`): no new search, no tools, no other file.
  The explanation is added to the chat, labelled with its source; it is not fact-checked.
  Requests for an explanation ("Explain …",
  "How does … work?", "Why …?") still get a Qwen-written answer with citation checks.
- Model choice applies to General chat only, from the models installed in local Ollama.
  The coding functions always use the Qwen2.5-Coder 3B model they were validated with.
- Chat history is stored in SQLite on this computer only, outside the repository:
  `~/Library/Application Support/LocalCodePilot/chats.sqlite3` on macOS (set
  `LOCALCODEPILOT_DATA_DIR` to change it). Schema: see `server/storage.py`. Earlier
  Streamlit chats lived only in browser memory and cannot be recovered.
- The server listens on 127.0.0.1 only, accepts only localhost Host headers, refuses
  cross-site writes, and has no file, shell or editing endpoints. Answers are not streamed.
- AI Agent (the `+` menu): see [AI Agent mode](#ai-agent-mode) below.
- Development: run the server, then `cd web && npm run dev` (http://127.0.0.1:5173, proxies `/api`).
- Interface checks with a scripted model: see [Verify](#verify).

## AI Agent mode

Choose **AI Agent** in the `+` menu. LocalCodePilot starts the supervised LangGraph agent from
`langchain-harness-lab/supervisor_5b.py` as a child process, with a fixed argument list, no shell and a
minimal environment. The agent runs in the harness's own Python environment; nothing from the harness
is imported into this server. How the parts fit together is described in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

**What it can do.** The agent answers directly, or it proposes **one** of these, shown as an inline
approval card:

- a read-only SamToolkit file check (`inspect_python` / `inspect_csv`, only inside
  `sam-toolkit-mcp/examples`), or
- a Wikipedia search.

The file tools expose no repository inspection, edit or execution operation. The macOS profile permits general reads.

**Approval.**

- Nothing runs until you type the card's code and approve. Deny, Cancel or the 240-second expiry run
  nothing.
- The harness supervisor keeps the final approval authority. `server/agent_bridge.py` relays one decision
  line over an inherited pipe, which the agent never receives.
- Every state-changing agent request needs four things: the page's own Origin, the `X-LCP-Agent` header,
  the session cookie that started the run, and a one-time token. The token is kept in memory only.

**What you see.**

- Every answer is labelled: direct answer, clarification, SamToolkit result, Wikipedia evidence, denied
  or stopped.
- Each answer carries a trace that separates supervisor-verified steps from agent-reported ones, and
  marks who wrote the final text.
- When nothing ran, the harness gives the reason in a fixed sentence: unsupported type, outside the
  workspace, one file per request, or missing name.
- Under Qwen's own replies, a note says there is no web search or live data.
- All agent, file and Wikipedia text is shown as plain text and is not fact-checked.
- Agent answers and their traces are saved in the local chat history, like other answers.

**Resource and permission guards.**

- One agent run at a time, never alongside another local model answer.
- A run will not start below 12 GiB free disk (you get a warning below 15 GiB) or at critical memory
  pressure. The agent itself stops before any model call below 8 GiB.
- The harness, the interpreter it runs on, and every directory above them must be writable only by you
  and root. Write access for the admin/wheel groups on root-owned system paths is accepted only while
  those groups contain no other account. The python.org interpreter the harness requires is installed
  root-owned and writable by the admin group. On a Mac with more than one admin account, the agent
  therefore refuses to start.

**Evidence.**

- The agent browser suite passed 70/70 in both layouts with a fake supervisor.
- Historical Phase 6D stopped at first decisions or cards. The [R1.3 results](EVIDENCE.md)
  include a real approval and one CSV execution through the Harness. The full live browser path remains unverified.

## Security notes

- The server listens on 127.0.0.1 only. It checks Host headers against DNS rebinding and refuses
  cross-site writes.
- There are no file, shell or editing endpoints. The source-reading routes take stored IDs, never a path
  from the browser.
- Local inference requires no API key. Avoid entering secrets in stored chats.
- Chat history lives outside the repository, at `~/Library/Application Support/LocalCodePilot/`. The
  file has mode 600 and the directory 700. The store refuses a database path inside the repository.
- Model output is unverified text. Citation and location checks confirm *where* code is, not that an
  explanation is correct.
- The agent's supervisor runs unsandboxed as you. Its model process and search worker run in macOS
  sandboxes. The harness keeps run logs (your requests, model output, approval codes) in its own
  `results/` directory. They are never published, but they are not encrypted.

## Limitations

- Fixed sibling names and python.org Python 3.12 are required. Relocated tests exposed intermittent
  denial of a permitted loopback connection. An approved tool call can also end in a fallback answer.
- Python pins constrain versions without artifact hashes. Keep optional Streamlit experiments separate.

- **One machine, one small model.** The results describe Qwen2.5-Coder 3B on one Apple Silicon Mac.
  Answers can be wrong.
- macOS only.

## Licences

- **This repository's source code** is released under the [MIT Licence](LICENSE).
- **The model is not part of this repository.** Qwen2.5-Coder-3B-Instruct is distributed by its authors
  under the **Qwen RESEARCH LICENSE AGREEMENT**, not under MIT. You download it yourself through Ollama
  and must follow its own terms. This repository contains no model weights, and its MIT licence does not
  change the model's terms.
- npm and Python dependencies are installed from their registries under their own licences. None are
  copied into this repository.
