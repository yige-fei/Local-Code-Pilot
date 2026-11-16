# LocalCodePilot

Local-first AI coding harness for Apple Silicon.

## Current implementation
- Qwen2.5-Coder 3B via Ollama
- Python API integration
- Local inference

## Planned
- LangChain / LangGraph orchestration
- Read-only repository inspection
- MCP integration
- Code-grounded explanations
- Evaluation and permission controls

## Setup from a fresh clone

Requires Python 3.12, Node.js 20.19+ and [Ollama](https://ollama.com) running locally with the model
the coding functions use:

    ollama pull hf.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF:Q4_K_M
    python3.12 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    cd web && npm ci && npm run build && cd ..

Offline checks (no model needed):

    .venv/bin/python -B -m unittest discover -s tests
    .venv/bin/python -B tools/benchmark_agent.py --check-fixtures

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

One-time setup (Node.js 20.19+; packages install into `web/node_modules` only):

    cd web && npm install && npm run build && cd ..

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
- Development: run the server, then `cd web && npm run dev` (http://127.0.0.1:5173, proxies `/api`).
- Interface checks with a scripted model (uses the installed Google Chrome):

      .venv/bin/python -B tests/ui_fake_server.py --data-dir /tmp/lcp-ui --port 8799
      cd web && node e2e/ui-check.mjs http://127.0.0.1:8799 /tmp/lcp-shots /tmp/lcp-ui
