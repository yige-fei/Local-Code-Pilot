"""AI Agent mode: the bridge between this web API and the supervised LangGraph agent.

The agent lives in its own project and Python environment (~/MCP-Toolbox/langchain-harness-lab). Nothing from
it is imported here: each request starts that project's supervisor as a child process with a FIXED argument
list (no shell), a minimal environment and two inherited pipes:

    this server --control pipe (one decision line)--> supervisor_5b.py --approval pipe
                <--events pipe (bounded JSON lines)--   |- agent  (sandbox: Ollama on localhost only)
                                                        '- worker (sandbox: HTTPS; only after an approval)

The supervisor keeps the final approval authority: it checks every approval card itself, shows only cards that
pass, and approves only the exact line "approve <CODE>" for the card it showed, once. This bridge adds the web
side of the same rule: a decision needs the browser session that started the run (HttpOnly SameSite=Strict
cookie), the run's unguessable one-time token and the exact digest and approval code of the card on screen.
Tokens live only in this process's memory; they are never written to SQLite, logs or the agent.

Events are classified as SUPERVISOR-VERIFIED (started, card, approval, search, result: observed or decided by
the supervisor) or AGENT-REPORTED (the agent's decision, validation, file-tool result and final text). All of
it is untrusted text for display only; the interface renders it as plain text.

One agent run at a time, and never while another local model answer is in progress (or vice versa): Qwen 3B
plus a second model would compete for memory on this machine. Every run has a deadline; on cancel, timeout,
shutdown or a protocol error the supervisor is asked to stop and then its whole process tree is killed.
"""

from __future__ import annotations

import ctypes
import grp
import hashlib
import hmac
import json
import os
import pwd
import re
import secrets
import shutil
import signal
import stat
import subprocess
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

HOME = Path.home()
# Owner setting captured once. Invalid layouts disable only agent requests.
TOOLBOX = Path(os.environ.get("LCP_TOOLBOX_ROOT", str(HOME / "MCP-Toolbox")))
FRAMEWORK_PYTHON = Path("/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12")
LAB = TOOLBOX / "langchain-harness-lab"
LAB_PYTHON = LAB / ".venv" / "bin" / "python"
SUPERVISOR = LAB / "supervisor_5b.py"
WORKSPACE_LABEL = str(TOOLBOX / "sam-toolkit-mcp" / "examples")  # fixed; never from the browser
AGENT_MODEL = "hf.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF:Q4_K_M"
ENV = {"PATH": "/usr/bin:/bin", "HOME": str(HOME), "LANG": "en_US.UTF-8"}
FILE_TOOLS = frozenset({"inspect_python", "inspect_csv"})
SEARCH_TOOL = "wiki_search"
CARD_KEYS = frozenset({"type", "tool", "arguments", "workspace", "user_reference", "request", "proposal_id",
                       "thread_id", "digest", "approval_code"})
MAX_REQUEST_CHARS = 4_000          # decision_validator.MAX_USER_CHARS
RUN_TIMEOUT_S = 600                # passed to the supervisor (--timeout); the bridge adds a grace period
RUN_GRACE_S = 30
APPROVAL_TIMEOUT_S = 240           # the bridge denies first; the supervisor's own limit is 300 s
STOP_GRACE_S = 5
EVENT_MAX_BYTES = 131_072
MAX_EVENTS = 64
MAX_OUTPUT_LINES = 200             # supervisor/agent console text: kept in memory only, never served or logged
STATUS_TTL_S = 60
STATUS_TIMEOUT_S = 120
# Starting a run needs 12 GiB free (one model load cost about 2 GiB of disk through swap in Phase 6C); the agent's
# own in-run stop (harness resource_guard.MIN_FREE_GIB) stays at 8 GiB before every model call.
MIN_FREE_GIB, WARN_FREE_GIB, WARN_PRESSURE, CRITICAL_PRESSURE = 12.0, 15.0, 2, 4
IN_RUN_MIN_FREE_GIB = 8.0  # informational: enforced by the agent, not here
KEEP_FINISHED = 20
COOKIE = "lcp_agent_session"
EVENT_TYPES = frozenset({"started", "card", "card_refused", "approval", "worker_started", "search", "agent_report",
                         "result", "events_truncated"})
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_ID = re.compile(r"^[0-9a-f]{32}$")

ACTIVE_STATES = ("starting", "running", "awaiting_approval", "executing", "stopping")
STATE_TEXT = {
    "starting": "Starting the supervised agent",
    "running": "Qwen is deciding",
    "awaiting_approval": "Waiting for your approval",
    "executing": "Running the approved operation",
    "stopping": "Stopping",
    "done": "Finished",
    "cancelled": "Cancelled",
    "failed": "Stopped by a safety check",
}


class BridgeError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


# ---------------------------------------------------------------- resources (read-only)

def free_gib() -> float:
    return shutil.disk_usage(HOME).free / 2**30


def memory_pressure_level() -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    value, size = ctypes.c_int(0), ctypes.c_size_t(ctypes.sizeof(ctypes.c_int))
    if libc.sysctlbyname(b"kern.memorystatus_vm_pressure_level", ctypes.byref(value), ctypes.byref(size), None, 0):
        raise OSError(ctypes.get_errno(), "sysctlbyname failed")
    return value.value


def resources() -> dict[str, Any]:
    """The start gate: a run starts only with MIN_FREE_GIB free and non-critical memory pressure. During the run
    the agent itself stops before any model call below IN_RUN_MIN_FREE_GIB (harness resource_guard)."""
    try:
        disk, level = round(free_gib(), 2), memory_pressure_level()
    except OSError:
        return {"ok": False, "readable": False, "detail": "Disk space or memory pressure could not be read."}
    ok = disk >= MIN_FREE_GIB and level < CRITICAL_PRESSURE
    warn = ok and (disk < WARN_FREE_GIB or level >= WARN_PRESSURE)
    if not ok:
        detail = (f"Only {disk:.1f} GiB of disk is free (at least {MIN_FREE_GIB:.0f} GiB is needed)"
                  if disk < MIN_FREE_GIB else "Memory pressure is critical") + "; the AI Agent will not start."
    elif warn:
        detail = (f"{disk:.1f} GiB free" + (f" (below the preferred {WARN_FREE_GIB:.0f} GiB)" if disk < WARN_FREE_GIB
                                             else "")
                  + ("; memory pressure is elevated" if level >= WARN_PRESSURE else "")
                  + f". The agent stops before calling the model if less than {IN_RUN_MIN_FREE_GIB:.0f} GiB is free.")
    else:
        detail = f"{disk:.1f} GiB free; memory pressure normal."
    return {"ok": ok, "readable": True, "warning": warn, "free_gib": disk, "memory_pressure_level": level,
            "min_free_gib": MIN_FREE_GIB, "warn_free_gib": WARN_FREE_GIB, "in_run_min_free_gib": IN_RUN_MIN_FREE_GIB,
            "critical_level": CRITICAL_PRESSURE, "detail": detail}


# ---------------------------------------------------------------- process trees (stdlib, no exec)

class _BsdInfo(ctypes.Structure):
    """<sys/proc_info.h> struct proc_bsdinfo (PROC_PIDTBSDINFO); 136 bytes."""
    _fields_ = [("flags", ctypes.c_uint32), ("status", ctypes.c_uint32), ("xstatus", ctypes.c_uint32),
                ("pid", ctypes.c_uint32), ("ppid", ctypes.c_uint32), ("uid", ctypes.c_uint32),
                ("gid", ctypes.c_uint32), ("ruid", ctypes.c_uint32), ("rgid", ctypes.c_uint32),
                ("svuid", ctypes.c_uint32), ("svgid", ctypes.c_uint32), ("rfu1", ctypes.c_uint32),
                ("comm", ctypes.c_char * 16), ("name", ctypes.c_char * 32), ("nfiles", ctypes.c_uint32),
                ("pgid", ctypes.c_uint32), ("pjobc", ctypes.c_uint32), ("tdev", ctypes.c_uint32),
                ("tpgid", ctypes.c_uint32), ("nice", ctypes.c_int32), ("start_sec", ctypes.c_uint64),
                ("start_usec", ctypes.c_uint64)]


def process_table() -> list[tuple[int, int, int, str]]:
    """(pid, ppid, pgid, start time) of this user's processes, through libproc. Empty if unavailable."""
    try:
        lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
        count = lib.proc_listallpids(None, 0)
        if count <= 0 or ctypes.sizeof(_BsdInfo) != 136:
            return []
        buf = (ctypes.c_int * (count + 256))()
        count = lib.proc_listallpids(buf, ctypes.sizeof(buf))
    except (OSError, AttributeError):
        return []
    uid, rows, info = os.getuid(), [], _BsdInfo()
    for pid in buf[:max(count, 0)]:
        if pid > 0 and lib.proc_pidinfo(pid, 3, 0, ctypes.byref(info), ctypes.sizeof(info)) == ctypes.sizeof(info) \
                and info.uid == uid:
            rows.append((pid, int(info.ppid), int(info.pgid), f"{info.start_sec}.{info.start_usec:06d}"))
    return rows


def process_tree(roots: set[int], table: list | None = None) -> dict[int, str]:
    """Live descendants of `roots` (and members of their process groups) -> start time. Never this process,
    its parent, its own process group or pid 1."""
    table = process_table() if table is None else table
    present = {pid for pid, *_ in table}
    found = {p for p in roots if p in present}
    groups = {pgid for pid, _, pgid, _ in table if pid in found} - {os.getpgrp(), 0, 1}
    changed = True
    while changed:
        changed = False
        for pid, ppid, pgid, _ in table:
            if pid not in found and (ppid in found or pgid in groups):
                found.add(pid)
                changed = True
    found -= {os.getpid(), os.getppid(), 0, 1}
    return {pid: start for pid, _, _, start in table if pid in found}


def kill_tree(roots: set[int], known: dict[int, str] | None = None) -> int:
    """Stop, then kill, the trees of `roots` (unreaped children only) plus recorded processes whose start time
    still matches (so a reused pid is never signalled). Returns the number of processes killed."""
    stopped: dict[int, str] = {}
    for _ in range(8):
        table = process_table()
        if not table:
            break
        current = {pid: start for pid, _, _, start in table}
        tree = process_tree(set(roots) | set(stopped), table)
        tree.update({p: s for p, s in (known or {}).items() if current.get(p) == s and p not in (os.getpid(), 1)})
        new = {p: s for p, s in tree.items() if p not in stopped}
        if not new:
            break
        for pid in new:
            try:
                os.kill(pid, signal.SIGSTOP)
            except OSError:
                pass
        stopped.update(new)
    for pid in stopped:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    return len(stopped)


class TreeMonitor(threading.Thread):
    """Records the supervisor's descendants (agent, MCP server, worker) while the run lasts, so they can be
    found and killed even if the supervisor itself is killed and they are re-parented."""

    def __init__(self, root: int, interval: float = 0.5):
        super().__init__(daemon=True)
        self.root, self.interval, self.seen, self._stop_event = root, interval, {}, threading.Event()

    def run(self) -> None:
        while not self._stop_event.is_set():
            self.seen.update(process_tree({self.root}))
            self._stop_event.wait(self.interval)

    def finish(self) -> dict[int, str]:
        self._stop_event.set()
        if self.is_alive():
            self.join(timeout=10)
        return dict(self.seen)


# ---------------------------------------------------------------- cards and events

def proposal_digest(thread_id: str, card: dict[str, Any]) -> str:
    """Same as the harness's wiki_capability.proposal_digest (recomputed here as an independent check)."""
    core = {k: card[k] for k in ("proposal_id", "tool", "arguments", "workspace")}
    if "search_spec" in card:
        core["search_spec"] = card["search_spec"]
    core["thread_id"] = thread_id
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def card_problem(card: Any, request: str) -> str | None:
    """Why a card from the supervisor cannot be shown, or None. The supervisor already checked it; this is the
    bridge's own, independent check of exactly what the user will be asked to approve."""
    if type(card) is not dict:
        return "card is not an object"
    tool = card.get("tool")
    keys = CARD_KEYS | ({"search_spec"} if tool == SEARCH_TOOL else set())
    if set(card) != keys or card.get("type") != "tool_approval_request":
        return "unexpected card fields"
    if tool not in FILE_TOOLS | {SEARCH_TOOL}:
        return "unknown tool"
    if card["request"] != request:
        return "card is for a different request"
    if card["workspace"] != WORKSPACE_LABEL:
        return "card is for a different workspace"
    for key in ("thread_id", "proposal_id", "user_reference"):
        if type(card[key]) is not str or not card[key] or len(card[key]) > 4_000:
            return f"bad {key}"
    args = card["arguments"]
    if tool == SEARCH_TOOL:
        spec = card["search_spec"]
        if (type(args) is not dict or set(args) != {"query"} or type(args["query"]) is not str or not args["query"]
                or type(spec) is not dict or spec.get("hostname") != "en.wikipedia.org" or spec.get("retries") != 0):
            return "bad search arguments"
    elif type(args) is not dict or set(args) != {"path"} or type(args["path"]) is not str or not args["path"]:
        return "bad file arguments"
    if type(card["digest"]) is not str or not _HEX64.match(card["digest"]):
        return "bad digest"
    if card["digest"] != proposal_digest(card["thread_id"], card):
        return "digest does not match the card"
    if card["approval_code"] != card["digest"][:8].upper():
        return "approval code does not match the digest"
    return None


def answer_kind(verified: dict[str, Any], reported: dict[str, Any] | None, state: str) -> str:
    """How the final text was produced (labels in the interface). Agent events are only used for labelling."""
    if state == "cancelled":
        return "cancelled"
    if state == "failed" or not reported:
        return "failed"
    events = [e for e in reported.get("events") or [] if type(e) is str]
    proposal = reported.get("proposal") if type(reported.get("proposal")) is dict else {}
    if any(e.startswith("guard:") for e in events):
        return "resource_stop"
    if "denied" in events:
        return "denied"
    if "replied" in events:  # a validated "answer" or "ask"; a question back to the user is a clarification
        decision = reported.get("decision") if type(reported.get("decision")) is dict else {}
        return "clarification" if decision.get("action") == "ask" else "direct"
    if "clarified" in events:
        return "clarification"
    if "execution_blocked_by_guard" in events or "failed_closed" in events:
        return "failed"
    if any(e.startswith("answered") for e in events):
        return "wikipedia" if proposal.get("tool") == SEARCH_TOOL else "mcp"
    return "failed"


# ---------------------------------------------------------------- explanations (deterministic; display only)
# They never change what runs. Why nothing ran is worded by the harness (clarification.py, Phase 6D); the bridge
# only adds what this agent cannot do, under Qwen's own replies.

LIMITS_TEXT = ("This AI Agent has no web search (such as Google or Bing) and no live data such as weather, "
               "prices or news. It can inspect one .py or .csv file in the workspace, or search Wikipedia when "
               "you ask explicitly and approve the search.")
_OUTSIDE_LIMITS = re.compile(  # the validator's other-provider words, plus requests for live data
    r"\b(?:google|bing|duckduckgo|duck\s*duck\s*go|ddg|yahoo|baidu|yandex|brave\s+search|perplexity|chatgpt|"
    r"web\s+search|internet\s+search|the\s+(?:web|internet|net)|online|"
    r"weather|forecast|stock\s+prices?|share\s+prices?|exchange\s+rates?|bitcoin|crypto(?:currency)?|news|"
    r"headlines|live\s+scores?|right\s+now|today|latest)\b", re.I)


def fixed_text_rule(reported: dict[str, Any] | None) -> str | None:
    """The harness rule that produced the final text (Phase 6D clarification wording), or None when the final
    text is Qwen's own reply or a tool answer. Read from the agent-reported events, for labelling only."""
    events = (reported or {}).get("events") if type(reported) is dict else None
    for e in events if type(events) is list else []:
        if type(e) is str and e.startswith(("clarification:", "ask_refined:")):
            return e.split(":", 1)[1][:64]
    return None


def notices(kind: str, request: str, reported: dict[str, Any] | None) -> list[str]:
    """What this agent cannot do, under replies Qwen wrote itself to provider / live-data requests. Since Phase
    6D, why nothing ran is explained by the harness's own fixed clarification text (clarification.py), so it is
    not repeated here; a fixed text is never followed by this note either."""
    if kind in ("direct", "clarification") and fixed_text_rule(reported) is None and type(request) is str \
            and _OUTSIDE_LIMITS.search(request):
        return [LIMITS_TEXT]
    return []


# ---------------------------------------------------------------- runs

@dataclass
class AgentRun:
    id: str
    conversation_id: str
    session: str
    request: str
    token: str | None
    started_at: float = field(default_factory=time.monotonic)
    state: str = "starting"
    seq: int = 0
    card: dict[str, Any] | None = None
    card_at: float | None = None
    decision: str | None = None          # what the user (or a timeout/cancel) decided, as sent to the supervisor
    decided_via: str | None = None       # user | expired | cancelled | protocol_error
    verified: dict[str, Any] = field(default_factory=dict)
    reported: dict[str, Any] | None = None
    problems: list[str] = field(default_factory=list)
    output: deque = field(default_factory=lambda: deque(maxlen=MAX_OUTPUT_LINES))
    proc: Any = None
    control_w: int | None = None
    monitor: TreeMonitor | None = None
    finished_at: float | None = None
    message_id: int | None = None
    killed: int = 0
    final_state: str = "cancelled"      # the state a stopping run ends in
    done: threading.Event = field(default_factory=threading.Event)

    def view(self) -> dict[str, Any]:
        """What the browser may see (never the token, the session or console output)."""
        expires = None
        if self.state == "awaiting_approval" and self.card_at is not None:
            expires = max(0, round(APPROVAL_TIMEOUT_S - (time.monotonic() - self.card_at)))
        return {"run_id": self.id, "conversation_id": self.conversation_id, "state": self.state,
                "state_text": STATE_TEXT.get(self.state, self.state), "request": self.request,
                "card": self.card if self.state == "awaiting_approval" else None,
                "approval_expires_in_s": expires, "decision": self.decision, "decided_via": self.decided_via,
                "elapsed_s": round((self.finished_at or time.monotonic()) - self.started_at, 1),
                "message_id": self.message_id, "finished": self.state not in ACTIVE_STATES}

    def trace(self) -> dict[str, Any]:
        """Stored with the answer (report.agent_run): supervisor-verified and agent-reported parts kept apart."""
        verified = {k: v for k, v in self.verified.items()}
        if self.card is not None:
            verified["card"] = self.card
        kind = answer_kind(verified, self.reported, self.state)
        return {"run_id": self.id, "request": self.request, "state": self.state, "kind": kind,
                "notices": notices(kind, self.request, self.reported),
                "text_rule": fixed_text_rule(self.reported),
                "verified": verified, "reported": self.reported,
                "bridge": {"decision_sent": self.decision, "decided_via": self.decided_via,
                           "problems": self.problems[:10], "processes_killed": self.killed,
                           "elapsed_s": round((self.finished_at or time.monotonic()) - self.started_at, 1)}}


Launcher = Callable[[str, int, int], list[str]]


def supervisor_command(request: str, control_fd: int, events_fd: int) -> list[str]:
    """The fixed argument list. The request is the only user text and comes after "--"."""
    return [str(LAB_PYTHON), "-I", str(SUPERVISOR), "--approval", "pipe", "--control-fd", str(control_fd),
            "--events-fd", str(events_fd), "--timeout", str(RUN_TIMEOUT_S), "--answer-mode", "evidence",
            "--", request]


ADMIN_GID = 80  # macOS "admin": its members can already act as root (sudo), so its write access is no new boundary


SYSTEM_GIDS = (0, ADMIN_GID)  # wheel, admin: the only groups whose write access on ROOT-OWNED paths is accepted


def group_is_root_or_you(gid: int) -> bool:
    """True when every account in the group (listed member or primary group) is root or the current user, so
    its write access adds no one. Checked on every use: adding another admin account makes the harness refuse."""
    try:
        members = set(grp.getgrgid(gid).gr_mem) | {u.pw_name for u in pwd.getpwall() if u.pw_gid == gid}
        return members <= {"root", pwd.getpwuid(os.getuid()).pw_name}
    except (KeyError, OSError):
        return False


def _writable_by_others(st: os.stat_result, directory: bool) -> bool:
    if st.st_uid not in (0, os.getuid()):
        return True
    if st.st_mode & 0o002:
        return not (directory and st.st_mode & 0o1000)  # a sticky directory (/tmp) protects existing entries
    if st.st_mode & 0o020:
        return not (st.st_uid == 0 and st.st_gid in SYSTEM_GIDS and group_is_root_or_you(st.st_gid))
    return False


def harness_problem() -> str | None:
    """The harness runs unsandboxed as you, so no one but you and root may be able to change it: each harness
    path, every directory above it, and (symlinks followed) the real interpreter and every directory above that.

    The venv's python is the python.org interpreter: root-owned, group admin, mode 775 (the installer's default).
    Group write on such root-owned system paths is accepted only while admin (or wheel) contains no account
    other than root and you; the harness's own files must not be group-writable at all."""
    for path in (LAB, SUPERVISOR, LAB_PYTHON):
        try:
            real = path.resolve(strict=True)
        except OSError:
            return "The agent harness is not installed in the configured toolbox."
        for p in dict.fromkeys([real, *real.parents, path.parent, *path.parent.parents]):
            try:
                st = os.stat(p)
            except OSError:
                return "The agent harness is not installed in the configured toolbox."
            if _writable_by_others(st, stat.S_ISDIR(st.st_mode)):
                return f"The agent harness path {p} is writable by other users; refusing to run it."
    if not os.access("/usr/bin/sandbox-exec", os.X_OK):
        return "macOS sandbox-exec is not available."
    return None


def installation_problem() -> str | None:
    """Only launch a canonical, owner-selected installation. Never import the other repo here."""
    if not TOOLBOX.is_absolute() or TOOLBOX == Path("/") or any(
            c in str(TOOLBOX) for c in ('"', chr(92))) or not str(TOOLBOX).isprintable():
        return "Invalid LCP_TOOLBOX_ROOT. Use a canonical absolute directory."
    try:
        if (SUPERVISOR.resolve(strict=True) != SUPERVISOR or not SUPERVISOR.is_file()
                or LAB_PYTHON.parent.resolve(strict=True) != LAB_PYTHON.parent):
            return "Unexpected symlink or invalid harness path."
        if (LAB_PYTHON.resolve(strict=True) != FRAMEWORK_PYTHON
                or not os.access(LAB_PYTHON, os.X_OK)):
            return "The harness requires python.org Python 3.12."
    except (OSError, RuntimeError, ValueError):
        return "The agent harness is not installed in the configured toolbox."
    return harness_problem()


class AgentBridge:
    def __init__(self, store: Any, turns: Any, launcher: Launcher | None = None,
                 resource_check: Callable[[], dict[str, Any]] = resources,
                 status_command: list[str] | None = None, approval_timeout_s: float = APPROVAL_TIMEOUT_S,
                 run_timeout_s: float = RUN_TIMEOUT_S + RUN_GRACE_S, check_harness: bool = True):
        self.store, self.turns = store, turns
        self.launcher = launcher or supervisor_command
        self.resource_check, self.check_harness = resource_check, check_harness
        self.status_command = status_command or [str(LAB_PYTHON), "-I", str(SUPERVISOR), "--status"]
        self.approval_timeout_s, self.run_timeout_s = approval_timeout_s, run_timeout_s
        self.runs: dict[str, AgentRun] = {}
        self.lock = turns._lock  # ONE lock for chat turns and agent runs (no lock-ordering problems)
        self._status_cache: tuple[float, dict] | None = None
        self._status_lock = threading.Lock()
        self._closed = False

    # -- status ---------------------------------------------------------------------------------------
    def harness_status(self, refresh: bool = False) -> dict[str, Any]:
        with self._status_lock:
            if not refresh and self._status_cache and time.monotonic() - self._status_cache[0] < STATUS_TTL_S:
                return self._status_cache[1]
            problem = installation_problem() if self.check_harness else None
            report = {"ok": False, "error": problem} if problem else self._run_status_probe()
            self._status_cache = (time.monotonic(), report)
            return report

    def _run_status_probe(self) -> dict[str, Any]:
        proc = None
        try:
            proc = subprocess.Popen(self.status_command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, cwd=str(LAB) if LAB.is_dir() else None, env=ENV,
                                    start_new_session=True, close_fds=True)
            out, _ = proc.communicate(timeout=STATUS_TIMEOUT_S)
            lines = out.decode("utf-8", "replace").strip().splitlines()
            data = json.loads(lines[-1]) if lines and len(out) < 65_536 else None
            return {"ok": True, **data} if type(data) is dict else {"ok": False, "error": "no status output"}
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return {"ok": False, "error": f"status check failed ({type(exc).__name__})"}
        finally:
            if proc is not None and proc.poll() is None:
                kill_tree({proc.pid})
                proc.wait()

    def active_for(self, session: str | None) -> dict[str, Any] | None:
        with self.lock:
            for run in self.runs.values():
                if run.session == session and run.state in ACTIVE_STATES:
                    return run.view()
        return None

    # -- start ----------------------------------------------------------------------------------------
    def start(self, conversation_id: str, session: str, content: Any) -> tuple[AgentRun, str]:
        if self._closed:
            raise BridgeError(503, "The server is shutting down.")
        if type(content) is not str or not content.strip():
            raise BridgeError(422, "Message is empty.")
        if len(content) > MAX_REQUEST_CHARS or "\x00" in content:
            raise BridgeError(422, f"AI Agent requests are limited to {MAX_REQUEST_CHARS} characters.")
        if not _ID.match(conversation_id) or not self.store.exists(conversation_id):
            raise BridgeError(404, "Chat not found.")
        if self.check_harness:
            problem = installation_problem()
            if problem:
                raise BridgeError(503, problem)
        res = self.resource_check()
        if not res.get("ok"):
            raise BridgeError(503, res.get("detail") or "Local resources are too low to run the AI Agent.")
        token = secrets.token_urlsafe(32)
        run = AgentRun(id=uuid.uuid4().hex, conversation_id=conversation_id, session=session, request=content,
                       token=token)
        with self.lock:
            if self.turns.agent_active:
                raise BridgeError(409, "An AI Agent request is already running; only one runs at a time.")
            if conversation_id in self.turns._busy:
                raise BridgeError(409, "This chat is still waiting for an answer.")
            if self.turns.model_turns:
                raise BridgeError(409, "Another local model answer is in progress. Try again when it finishes.")
            self.turns.agent_active = run.id
            self.turns._busy.add(conversation_id)
            self.runs[run.id] = run
            self._prune()
        try:
            self.store.add_message(conversation_id, "user", content, "agent", retitle=True,
                                   report={"agent_request": True, "run_id": run.id})
            self._launch(run)
        except BaseException:
            run.state = "failed"
            run.problems.append("the supervisor could not be started")
            self._finish(run)
            raise BridgeError(500, "The supervised agent could not be started.") from None
        return run, token

    def _launch(self, run: AgentRun) -> None:
        control_r, control_w = os.pipe()
        events_r, events_w = os.pipe()
        try:
            cmd = self.launcher(run.request, control_r, events_w)
            run.proc = subprocess.Popen(cmd, pass_fds=(control_r, events_w), stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=str(LAB)
                                        if LAB.is_dir() else None, env=ENV, start_new_session=True,
                                        close_fds=True)
        except BaseException:
            for fd in (control_r, control_w, events_r, events_w):
                os.close(fd)
            raise
        os.close(control_r)
        os.close(events_w)
        run.control_w = control_w
        run.state = "running"
        run.monitor = TreeMonitor(run.proc.pid)
        run.monitor.start()
        threading.Thread(target=self._read_events, args=(run, events_r), daemon=True).start()
        threading.Thread(target=self._drain_output, args=(run,), daemon=True).start()
        threading.Thread(target=self._watch, args=(run,), daemon=True).start()

    # -- events ---------------------------------------------------------------------------------------
    def _read_events(self, run: AgentRun, fd: int) -> None:
        with os.fdopen(fd, "rb") as stream:
            while True:
                line = stream.readline(EVENT_MAX_BYTES + 1)
                if not line:
                    break
                problem = self._apply_event(run, line)
                if problem:
                    run.problems.append(f"protocol: {problem}")
                    self._stop(run, "failed", "protocol_error")
                    for _ in iter(lambda: stream.readline(EVENT_MAX_BYTES + 1), b""):
                        pass  # drain so the supervisor never blocks on a full pipe
                    break

    def _apply_event(self, run: AgentRun, line: bytes) -> str | None:
        if len(line) > EVENT_MAX_BYTES or not line.endswith(b"\n"):
            return "event too large or truncated"
        try:
            event = json.loads(line.decode("ascii"))
        except (UnicodeDecodeError, ValueError):
            return "event is not ASCII JSON"
        if type(event) is not dict or event.get("type") not in EVENT_TYPES:
            return "unknown event type"
        with self.lock:
            if event.get("seq") != run.seq + 1 or run.seq >= MAX_EVENTS:
                return "events out of order"
            run.seq += 1
            kind = event["type"]
            if kind == "started":
                if type(event.get("agent_pid")) is not int or "started" in run.verified:
                    return "bad started event"
                run.verified["started"] = {"agent_pid_recorded": True, "answer_mode": event.get("answer_mode")}
            elif kind == "card":
                problem = card_problem(event.get("card"), run.request)
                if problem or run.card is not None or run.state != "running":
                    return f"approval card refused by the bridge ({problem or 'unexpected card'})"
                run.card, run.card_at, run.state = event["card"], time.monotonic(), "awaiting_approval"
            elif kind == "card_refused":
                run.verified["card_refused"] = str(event.get("reason"))[:200]
            elif kind == "approval":
                decision = event.get("decision")
                if decision not in ("approve", "deny") or run.card is None or "approval" in run.verified:
                    return "bad approval event"
                if decision == "approve" and run.decision != "approve":
                    return "the supervisor reported an approval the user did not give"
                run.verified["approval"] = {"decision": decision, "via": str(event.get("via"))[:60],
                                            "tool": event.get("tool"), "digest": event.get("digest")}
                if run.state == "awaiting_approval":  # e.g. the supervisor's own timeout
                    run.state = "running"
            elif kind == "worker_started":
                if run.verified.get("approval", {}).get("decision") != "approve":
                    return "a worker started without an approval"
                run.verified["worker_started"] = True
            elif kind == "search":
                if run.verified.get("approval", {}).get("decision") != "approve" or "search" in run.verified:
                    return "unexpected search event"
                run.verified["search"] = _search_view(event)
            elif kind == "agent_report":
                if type(event.get("report")) is not dict or run.reported is not None:
                    return "bad agent report"
                run.reported = event["report"]
            elif kind == "result":
                run.verified["result"] = {k: event.get(k) for k in ("agent_exit", "ended", "approval_requests",
                                                                   "searches", "cleanup")}
            elif kind == "events_truncated":
                run.problems.append("the supervisor truncated its events")
        return None

    def _drain_output(self, run: AgentRun) -> None:
        with run.proc.stdout:  # closed at end of output: one descriptor per run would otherwise stay open
            for raw in iter(lambda: run.proc.stdout.readline(8_192), b""):
                run.output.append(raw.decode("utf-8", "replace").rstrip("\n"))

    # -- decisions --------------------------------------------------------------------------------------
    def decide(self, run_id: str, session: str | None, body: dict[str, Any]) -> dict[str, Any]:
        decision, token = body.get("decision"), body.get("token")
        digest, code = body.get("digest"), body.get("approval_code")
        if decision not in ("approve", "deny"):
            raise BridgeError(422, "Decision must be approve or deny.")
        with self.lock:
            run = self.runs.get(run_id)
            if run is None or not session or not hmac.compare_digest(run.session, session):
                raise BridgeError(404, "This agent run is not active in this browser session.")
            if run.decision is not None or run.token is None:
                raise BridgeError(409, "A decision for this request was already made; it cannot be changed or repeated.")
            if run.state != "awaiting_approval" or run.card is None:
                raise BridgeError(409, "This request is not waiting for approval.")
            if type(token) is not str or not hmac.compare_digest(token, run.token):
                raise BridgeError(403, "Invalid approval token.")
            if time.monotonic() - run.card_at > self.approval_timeout_s:
                raise BridgeError(409, "This approval request has expired and was denied.")
            if digest != run.card["digest"]:
                raise BridgeError(409, "This approval card is out of date.")
            if decision == "approve" and code != run.card["approval_code"]:
                raise BridgeError(422, "The approval code does not match the card.")
            self._send_decision(run, decision, "user")
            return run.view()

    def _send_decision(self, run: AgentRun, decision: str, via: str) -> None:
        """Caller holds the lock. One line, then the pipe is closed: a second decision is impossible."""
        run.decision, run.decided_via, run.token = decision, via, None
        line = f"approve {run.card['approval_code']}\n" if decision == "approve" and run.card else "deny\n"
        if run.control_w is not None:
            try:
                os.write(run.control_w, line.encode("ascii"))
            except OSError:
                pass
            try:
                os.close(run.control_w)
            except OSError:
                pass
            run.control_w = None
        if run.state == "awaiting_approval":
            run.state = "executing" if decision == "approve" else "running"

    def cancel(self, run_id: str, session: str | None) -> dict[str, Any]:
        with self.lock:
            run = self.runs.get(run_id)
            if run is None or not session or not hmac.compare_digest(run.session, session):
                raise BridgeError(404, "This agent run is not active in this browser session.")
            if run.state not in ACTIVE_STATES:
                raise BridgeError(409, "This agent run has already finished.")
        self._stop(run, "cancelled", "cancelled")
        return run.view()

    def get(self, run_id: str, session: str | None) -> dict[str, Any]:
        with self.lock:
            run = self.runs.get(run_id)
            if run is None or not session or not hmac.compare_digest(run.session, session):
                raise BridgeError(404, "This agent run is no longer available (it may have ended when the server "
                                       "restarted).")
            return run.view()

    # -- lifecycle --------------------------------------------------------------------------------------
    def _stop(self, run: AgentRun, final_state: str, via: str) -> None:
        """Deny if still undecided, ask the supervisor to stop (SIGTERM: it kills its agent and worker), then
        kill whatever is left of its tree."""
        with self.lock:
            if run.state not in ACTIVE_STATES or run.state == "stopping":
                return
            if run.decision is None:
                self._send_decision(run, "deny", via)
            elif run.control_w is not None:
                os.close(run.control_w)
                run.control_w = None
            run.state, run.final_state = "stopping", final_state
        proc = run.proc
        if proc is not None and proc.poll() is None:
            try:
                os.kill(proc.pid, signal.SIGTERM)
            except OSError:
                pass
            try:
                proc.wait(timeout=STOP_GRACE_S)
            except subprocess.TimeoutExpired:  # it did not stop: kill its whole tree (not reaped yet)
                run.killed += kill_tree({proc.pid}, dict(run.monitor.seen) if run.monitor else {})

    def _watch(self, run: AgentRun) -> None:
        """Approval expiry, the overall deadline, then cleanup and storing the answer."""
        proc = run.proc
        while proc.poll() is None:
            now = time.monotonic()
            with self.lock:
                expired = (run.state == "awaiting_approval" and run.decision is None and run.card_at is not None
                           and now - run.card_at > self.approval_timeout_s)
                if expired:
                    self._send_decision(run, "deny", "expired")
            if now - run.started_at > self.run_timeout_s and run.state != "stopping":
                run.problems.append("the run exceeded its time limit")
                self._stop(run, "failed", "timeout")
            try:
                proc.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                pass
        self._finish(run)

    def _finish(self, run: AgentRun) -> None:
        proc = run.proc
        known = run.monitor.finish() if run.monitor else {}
        roots = {proc.pid} if proc is not None and proc.returncode is None else set()
        run.killed += kill_tree(roots, known)  # anything the supervisor left behind (normally nothing)
        if proc is not None:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        time.sleep(0.05)  # let the event reader take the last lines
        with self.lock:
            if run.state in ("stopping",):
                run.state = run.final_state
            elif run.state in ACTIVE_STATES:
                result = run.verified.get("result")
                if run.state == "awaiting_approval" or result is None or run.reported is None:
                    run.state = "failed"
                    if result is None:
                        run.problems.append("the supervisor ended without a result")
                else:
                    run.state = "done"
            if run.control_w is not None:
                os.close(run.control_w)
                run.control_w = None
            run.token, run.finished_at = None, time.monotonic()
        self._store_answer(run)
        with self.lock:
            if self.turns.agent_active == run.id:
                self.turns.agent_active = None
            self.turns._busy.discard(run.conversation_id)
        run.done.set()

    def _store_answer(self, run: AgentRun) -> None:
        trace = run.trace()
        final = (run.reported or {}).get("final") if run.state == "done" else None
        if run.state == "cancelled":
            content, status, level = "Cancelled. " + _nothing_ran(trace), "AGENT_CANCELLED", "warning"
        elif run.state != "done" or type(final) is not str or not final:
            content, status, level = ("The AI Agent stopped before it could answer. " + _nothing_ran(trace),
                                      "AGENT_FAILED", "error")
        else:
            content, status, level = final, f"AGENT_{trace['kind'].upper()}", (
                "warning" if trace["kind"] in ("denied", "resource_stop", "failed") else "success")
        try:
            message = self.store.add_message(
                run.conversation_id, "assistant", content, "agent", model=AGENT_MODEL, status=status,
                level=level, error=status == "AGENT_FAILED",
                elapsed_ms=int(((run.finished_at or time.monotonic()) - run.started_at) * 1000),
                report={"agent_run": trace})
            run.message_id = message["id"]
        except Exception:  # e.g. the chat was deleted meanwhile
            run.problems.append("the answer could not be stored")

    def _prune(self) -> None:
        finished = [r for r in self.runs.values() if r.state not in ACTIVE_STATES]
        for run in sorted(finished, key=lambda r: r.started_at)[:-KEEP_FINISHED or None]:
            self.runs.pop(run.id, None)

    def shutdown(self) -> None:
        """Server shutdown: deny every pending approval, stop every run, wait for cleanup."""
        self._closed = True
        with self.lock:
            active = [r for r in self.runs.values() if r.state in ACTIVE_STATES]
        for run in active:
            run.problems.append("the server shut down")
            self._stop(run, "cancelled", "cancelled")
        for run in active:
            run.done.wait(timeout=20)


def _nothing_ran(trace: dict[str, Any]) -> str:
    verified = trace["verified"]
    if verified.get("approval", {}).get("decision") == "approve":
        return "An approved operation may have started; see the trace for what the supervisor recorded."
    return "No tool was run and no search was made."


def _search_view(event: dict[str, Any]) -> dict[str, Any]:
    results = event.get("results") if type(event.get("results")) is list else []
    rows = [{"title": str(r.get("title", ""))[:300], "url": str(r.get("url", ""))[:500],
             "snippet": str(r.get("snippet", ""))[:1_000]} for r in results[:5] if type(r) is dict]
    keep = ("status", "http_status", "requests", "bytes", "seconds", "error", "reason", "query", "host")
    return {**{k: event.get(k) for k in keep if k in event}, "results": rows}
