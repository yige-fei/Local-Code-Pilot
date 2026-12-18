"""Interface-testing server: the real API, storage and backend pipelines, with a
scripted stand-in for Ollama. Not a unit test (not discovered by unittest).

    .venv/bin/python -B tests/ui_fake_server.py --data-dir /tmp/lcp-ui --port 8799

Search, investigation and debugging run their real Python code (repository reads,
evidence and citation checks); only the model replies are scripted. A file named
OLLAMA_DOWN in the data directory makes every model call and status check fail.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path
from urllib.error import URLError

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import uvicorn  # noqa: E402

from server import agent_bridge, api, storage  # noqa: E402
from tools import chat_service as chat  # noqa: E402
from tools import selected_code  # noqa: E402

SECOND_MODEL = "llama3.2:3b"
GENERAL_REPLY = """Here is a short overview, answered by **{model}**.

| Function | Reads the repository | Model |
|---|---|---|
| General chat | No | Selectable |
| Search codebase | Yes, read-only | Qwen2.5-Coder 3B |

1. Messages are stored locally in SQLite.
2. Code blocks keep their formatting:

```python
def fibonacci(n: int) -> list[int]:
    \"\"\"Return the first n Fibonacci numbers, with a deliberately long line to check horizontal scrolling inside code blocks.\"\"\"
    values = [0, 1]
    while len(values) < n:
        values.append(values[-1] + values[-2])
    return values[:n]
```

Inline code such as `general_reply()` is styled too."""


class Models:
    def __init__(self, data_dir: Path):
        self.flag = data_dir / "OLLAMA_DOWN"

    def snapshot(self, refresh=False):
        if self.flag.exists():
            return {"ok": False, "detail": chat.describe_error(URLError(ConnectionRefusedError(61, "x"))),
                    "models": []}
        return {"ok": True, "detail": "Connected to local Ollama.", "models": [
            {"name": api.CODING_MODEL, "label": api.model_label(api.CODING_MODEL), "parameter_size": "3.1B",
             "quantization": "Q4_K_M", "supported": True, "coding": True},
            {"name": SECOND_MODEL, "label": "llama3.2", "parameter_size": "3.2B", "quantization": "Q4_K_M",
             "supported": True, "coding": False},
            {"name": "nomic-embed-text:latest", "label": "nomic-embed-text", "parameter_size": "137M",
             "quantization": "F16", "supported": False, "coding": False}]}


def scripted(data_dir: Path):
    def invoke(payload):
        if (data_dir / "OLLAMA_DOWN").exists():
            raise URLError(ConnectionRefusedError(61, "Connection refused"))
        time.sleep(0.8)  # long enough to see the loading state
        system = payload["messages"][0]["content"]
        user = payload["messages"][-1]["content"]
        schema = payload.get("format")
        if schema:  # tool routing
            actions = schema["properties"]["action"]["enum"]
            if "finish" in actions:
                return _reply(json.dumps({"action": "finish", "query": ""}))
            word = re.search(r"\b([a-z]+_[a-z_]+)\b", user)
            return _reply(json.dumps({"action": "search_repository_code",
                                      "query": word.group(1) if word else "check_ollama"}))
        if system == selected_code.INSTRUCTIONS:  # Explain Selected Code: cite the first given line
            label = re.search(r"^(\S+:\d+)\| ", user, re.MULTILINE)
            return _reply(f"## 1. What it does\nIt is the selected code ({label.group(1)}).\n\n"
                          "## 5. Not verified\nIts callers and the functions it calls were not shown.")
        if system.startswith("You are LocalCodePilot"):
            return _reply(GENERAL_REPLY.format(model=payload["model"]))
        cited = re.search(r">> (\d+)\|", user)
        path = re.search(r"#\d+ (\S+\.py) lines", user)
        if "## Root cause" in system and cited and path:
            return _reply(f"## Root cause\nThe code at {path.group(1)}:{cited.group(1)} raised the error "
                          "because its input was outside the accepted range.\n"
                          "Unconfirmed: which values the caller passed.\n\n## Suggested fix\n"
                          "Check the range before calling the function.")
        found = (re.search(r"([\w/]+\.py):(\d+)", user)
                 or re.search(r'"path": "([\w/]+\.py)", "line": (\d+)', user))
        if found:
            return _reply(f"`check_ollama` is defined at {found.group(1)}:{found.group(2)}. It asks the "
                          "local Ollama endpoint which models are installed.")
        return _reply("I could not find this in the evidence.")
    return invoke


def _reply(text):
    return {"message": {"content": text}}


FAKE_SUPERVISOR = Path(__file__).resolve().parent / "fake_supervisor.py"
AGENT_SCENARIOS = [("../", "outside"), ("both ", "two_files"), ("xlsx", "rejected_xlsx"),
                   ("spreadsheet", "ask"), ("google", "provider"),
                   ("hostile", "hostile"), ("malformed", "malformed"), ("wikipedia", "card:wiki_search"),
                   (".csv", "card:inspect_csv"), (".py", "card:inspect_python")]


def agent_options(data_dir: Path, approval_timeout: float) -> dict:
    """AI Agent with tests/fake_supervisor.py: no model, no MCP server, no sandbox, no network. The scenario is
    chosen from words in the request; LOW_DISK in the data directory simulates a resource refusal."""
    def launcher(request, control_fd, events_fd):
        low = request.lower()
        scenario = next((sc for word, sc in AGENT_SCENARIOS if word in low), "direct")
        return [sys.executable, "-I", str(FAKE_SUPERVISOR), scenario, agent_bridge.WORKSPACE_LABEL,
                "--control-fd", str(control_fd),
                "--events-fd", str(events_fd), "--", request]

    def resource_check():
        if (data_dir / "LOW_DISK").exists():
            return {"ok": False, "detail": "Only 7.2 GiB of disk is free (at least 12 GiB is needed); "
                                           "the AI Agent will not start."}
        return {"ok": True, "warning": False, "free_gib": 42.0, "memory_pressure_level": 1, "detail": "42.0 GiB free."}

    status = {"harness": "LangChain + LangGraph agent (Phase 5C), supervised", "sandbox_exec": True,
              "agent_sandbox": "localhost:11434 only (scripted test server)", "approval": "every tool call needs a "
              "human decision; at most one per request", "wikipedia": {"available": True, "provider":
              "Wikipedia (MediaWiki Action API)", "hostname": "en.wikipedia.org", "max_results": 5,
              "rate_limit": {"readable": True, "searches_last_hour": 0, "max_per_hour": 30}},
              "agent_probe": {"ok": True, "versions": {"langchain": "test", "langgraph": "test"},
                              "model": {"ok": True, "model": chat.MODEL},
                              "mcp": {"ok": True, "server": "SamToolkit (stdio, read-only)",
                                      "tools": ["inspect_csv", "inspect_python"]},
                              "samtoolkit_web_search": {"exposed_to_agent": False, "code_lock_closed": True}}}
    return {"launcher": launcher, "resource_check": resource_check, "check_harness": False,
            "approval_timeout_s": approval_timeout,
            "status_command": [sys.executable, "-c", f"print({json.dumps(json.dumps(status))})"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8799)
    parser.add_argument("--approval-timeout", type=float, default=240)
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    app = api.create_app(storage.ChatStore(args.data_dir / "chats.sqlite3"), Models(args.data_dir),
                         scripted(args.data_dir), port=args.port,
                         agent_options=agent_options(args.data_dir, args.approval_timeout))
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
