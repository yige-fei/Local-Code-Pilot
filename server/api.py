"""Thin localhost API between the React interface and the existing Python services.

Every answer comes from tools/chat_service.py, unchanged:
    general     -> chat_service.general_reply   (the only path that honours a model choice)
    search      -> chat_service.search_reply  (source-first discovery; explanation
                   requests go to codebase_reply, the structured read-only agent)
    investigate -> chat_service.investigate_reply
    debug       -> chat_service.debug_reply
The coding paths are validated with one model and keep using it (agent.MODEL).

There are no filesystem, shell or editing endpoints. The two source-reading routes take
only ids, never a path from the browser: View code re-reads a location already listed in a
stored Search Codebase answer (chat_service.view_location: guarded reader, at most 20 lines,
refused if the code changed); Explain this code re-reads a shown excerpt or listed location the
same way and, only if it still matches, asks the coding model once to explain exactly those
lines (chat_service.explain_selected; no search, no tools). Requests are bounded and
validated; the server accepts only 127.0.0.1/localhost Host headers (DNS
rebinding), rejects cross-site writes, and allows CORS only for the listed
development origins. Chat history goes to the local SQLite store.

AI Agent (server/agent_bridge.py) has its own routes under /api/agent. It starts the supervised LangGraph agent
of ~/MCP-Toolbox/langchain-harness-lab as a child process; every state-changing agent route requires an allowed
Origin header (a missing one is refused), the X-LCP-Agent header (forces a CORS preflight that other origins
fail) and the browser session cookie that started the run; a decision also needs that run's one-time token.
One agent run at a time, and never alongside another local model answer.
"""

import contextlib
import secrets

import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable
from urllib.request import ProxyHandler, Request, build_opener

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request as HTTPRequest
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from tools import chat_service as chat
from tools import structured_agent as agent

from . import agent_bridge
from .storage import FUNCTIONS, ChatStore, clean_title

CODING_MODEL = agent.MODEL
DEFAULT_PORT = 8765
DEV_ORIGINS = ("http://127.0.0.1:5173", "http://localhost:5173")
MAX_BODY_BYTES = 64 * 1024
MAX_MODELS = 25
LIMITS = {  # characters, matching the limits each backend function enforces
    "general": chat.MAX_INPUT_CHARS,
    "search": agent.MAX_QUESTION_CHARS,
    "investigate": agent.MAX_QUESTION_CHARS,
    "debug": chat.MAX_DEBUG_INPUT_CHARS,
    "agent": agent_bridge.MAX_REQUEST_CHARS,
}
TURN_FUNCTIONS = ("general", "search", "investigate", "debug")  # AI Agent uses the /api/agent routes
AGENT_BUSY = "The AI Agent is running. Wait for it to finish, or cancel it, before asking the local model again."
AGENT_UNAVAILABLE = [
    "SamToolkit web_search (Ollama hosted search): locked in SamToolkit and not exposed to the agent",
    "Writing, editing or deleting files; running commands or code",
    "General web browsing and search providers other than Wikipedia",
    "More than one tool call or search per request, and automatic approvals",
    "Files outside the authorised SamToolkit workspace",
]
_ID = re.compile(r"^[0-9a-f]{32}$")
WEB_DIST = Path(__file__).resolve().parent.parent / "web" / "dist"

Invoke = Callable[[dict[str, Any]], dict[str, Any]]


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status, self.message = status, message


# ---------------------------------------------------------------- local models

def model_label(name: str) -> str:
    """'hf.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF:Q4_K_M' -> 'Qwen2.5-Coder-3B-Instruct'."""
    base = name.split(":", 1)[0].rsplit("/", 1)[-1]
    return re.sub(r"[-_.]?gguf$", "", base, flags=re.IGNORECASE) or name


class OllamaModels:
    """Installed Ollama models that can chat, from the fixed local endpoint (no proxies)."""

    def __init__(self, opener: Any = None, ttl: float = 15.0):
        self.opener = opener or build_opener(ProxyHandler({}))
        self.ttl, self._cached, self._at = ttl, None, 0.0
        self._lock = threading.Lock()
        self.base = chat.OLLAMA_TAGS_URL.rsplit("/api/", 1)[0]

    def _get(self, path: str, body: dict[str, Any] | None = None) -> Any:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = Request(self.base + path, data=data, method="GET" if body is None else "POST",
                          headers={"Content-Type": "application/json"})
        with self.opener.open(request, timeout=3) as response:
            return json.load(response)

    def snapshot(self, refresh: bool = False) -> dict[str, Any]:
        with self._lock:
            if not refresh and self._cached and time.monotonic() - self._at < self.ttl:
                return self._cached
            self._cached, self._at = self._fetch(), time.monotonic()
            return self._cached

    def _fetch(self) -> dict[str, Any]:
        try:
            tags = self._get("/api/tags")
        except Exception as exc:
            return {"ok": False, "detail": chat.describe_error(exc), "models": []}
        models = []
        for entry in [m for m in tags.get("models", []) if type(m) is dict][:MAX_MODELS]:
            name = entry.get("name")
            if type(name) is not str or not name:
                continue
            try:
                capabilities = self._get("/api/show", {"model": name}).get("capabilities")
            except Exception:
                capabilities = None
            supported = ("completion" in capabilities if isinstance(capabilities, list)
                         else "embed" not in name.lower())
            details = entry.get("details") if type(entry.get("details")) is dict else {}
            models.append({
                "name": name, "label": model_label(name),
                "parameter_size": details.get("parameter_size"),
                "quantization": details.get("quantization_level"),
                "supported": bool(supported),
                "coding": name == CODING_MODEL,
            })
        names = [m["name"] for m in models]
        if CODING_MODEL not in names:
            detail = f"Ollama is running, but '{CODING_MODEL}' is not pulled."
            return {"ok": False, "detail": detail, "models": models}
        return {"ok": True, "detail": "Connected to local Ollama.", "models": models}


# ---------------------------------------------------------------- turns

def selection_label(selection: dict[str, Any], source: dict[str, Any]) -> str:
    """The user message recorded for an explanation request (shown in the chat)."""
    name = selection.get("name")
    where = (f"{source['path']} lines {source['start_line']}–{source['end_line']}"
             if source["end_line"] != source["start_line"] else f"{source['path']} line {source['start_line']}")
    return f"Explain this code: {name} · {where}" if name else f"Explain this code: {where}"


def _report_for_storage(report: dict[str, Any]) -> dict[str, Any]:
    """Drop fields that only duplicate the stored message content."""
    return {k: v for k, v in report.items() if k != "answer"}


class Turns:
    """Runs one user turn through the existing backend function and stores both messages."""

    def __init__(self, store: ChatStore, models: Any, invoke: Invoke | None = None):
        self.store, self.models = store, models
        self.invoke = invoke  # None: the real local Ollama client
        self._busy: set[str] = set()
        self._lock = threading.Lock()  # also the AI Agent bridge's lock: one lock for both
        self.agent_active: str | None = None  # run id of the AI Agent run in progress (set by the bridge)
        self.model_turns = 0  # turns in progress that call a local model

    def _begin(self, conversation_id: str, uses_model: bool) -> None:
        with self._lock:
            if conversation_id in self._busy:
                raise ApiError(409, "This chat is still waiting for an answer.")
            if uses_model and self.agent_active:
                raise ApiError(409, AGENT_BUSY)
            self._busy.add(conversation_id)
            self.model_turns += uses_model

    def _end(self, conversation_id: str, uses_model: bool) -> None:
        with self._lock:
            self._busy.discard(conversation_id)
            self.model_turns -= uses_model

    @staticmethod
    def uses_model(content: str, function: str) -> bool:
        """Source-first Search Codebase answers never call a model; everything else may."""
        return not (function == "search" and not chat.code_locator.wants_explanation(content))

    def _ollama(self) -> Invoke:
        return self.invoke or agent.local_ollama_invoke

    def validate(self, body: dict[str, Any]) -> tuple[str, str, str]:
        content, function, model = body.get("content"), body.get("function"), body.get("model")
        if function not in TURN_FUNCTIONS:
            raise ApiError(422, "Unknown function." if function not in FUNCTIONS
                           else "AI Agent requests use the agent routes.")
        if type(content) is not str or not content.strip():
            raise ApiError(422, "Message is empty.")
        if len(content) > LIMITS[function] or "\x00" in content:
            raise ApiError(422, f"Messages for this function are limited to {LIMITS[function]} characters.")
        if model is not None and (type(model) is not str or len(model) > 300):
            raise ApiError(422, "Invalid model.")
        if function != "general":
            if model not in (None, CODING_MODEL):
                raise ApiError(422, "Coding functions always use the validated model "
                                    f"{model_label(CODING_MODEL)}.")
            return content, function, CODING_MODEL
        model = model or CODING_MODEL
        snapshot = self.models.snapshot()
        if not snapshot["ok"] and not snapshot["models"]:
            # Ollama is unreachable: let the turn run so the connection error is
            # recorded in the chat (with Retry) instead of a misleading model error.
            return content, function, model
        available = {m["name"] for m in snapshot["models"] if m["supported"]}
        if model not in available:
            raise ApiError(422, "That model is not installed in local Ollama, or it cannot chat.")
        return content, function, model

    def run(self, conversation_id: str, content: str, function: str, model: str) -> dict[str, Any]:
        uses_model = self.uses_model(content, function)
        self._begin(conversation_id, uses_model)
        try:
            return self._run(conversation_id, content, function, model)
        finally:
            self._end(conversation_id, uses_model)

    def _run(self, conversation_id: str, content: str, function: str, model: str) -> dict[str, Any]:
        conversation = self.store.get(conversation_id)
        if conversation is None:
            raise ApiError(404, "Chat not found.")
        history = [{"role": m["role"], "content": m["content"], "error": m["error"]}
                   for m in conversation["messages"] if m["function"] == "general"]
        user = self.store.add_message(
            conversation_id, "user", content, function, retitle=True,
            report={"traceback": True} if chat.looks_like_traceback(content) else None)
        started = time.monotonic()
        fields: dict[str, Any]
        try:
            fields = self._answer(history, content, function, model)
        except Exception as exc:  # never lose the conversation over a backend failure
            fields = {"content": f"Unexpected local error ({type(exc).__name__}).",
                      "status": "UNEXPECTED_ERROR", "level": "error", "error": True}
        assistant = self.store.add_message(
            conversation_id, "assistant", fields.pop("content"), function, model=model,
            elapsed_ms=int((time.monotonic() - started) * 1000), **fields)
        return {"user": user, "assistant": assistant,
                "conversation": self.store.summary(conversation_id)}

    def explain(self, conversation_id: str, message_id: int, kind: str, n: int) -> dict[str, Any]:
        """Explain Selected Code: the selection comes from the stored answer (ids only), is re-read
        and re-checked, then explained by one model call. A changed or unreadable source is refused
        (409) before anything is stored or any model is asked."""
        self._begin(conversation_id, True)
        try:
            entry = stored_selection(self.store, conversation_id, message_id, kind, n)
            started = time.monotonic()
            source = chat.selected_source(kind, entry)
            if source.get("status") != chat.code_locator.VIEW_OK:
                raise ApiError(409, source.get("detail") or "This code cannot be explained.")
            selection = {"message_id": message_id, "kind": kind, "n": n,
                         **{k: entry.get(k) for k in ("name", "basis", "definition")}}
            user = self.store.add_message(
                conversation_id, "user", selection_label(selection, source), "search",
                report={"explain_request": {k: selection[k] for k in ("message_id", "kind", "n")}})
            try:
                report = chat.explain_selected(selection, source, self._ollama())
            except Exception as exc:  # never lose the conversation over a backend failure
                report = {"explain_selected": True, "answer": "", "status": "UNEXPECTED_ERROR", "level": "error",
                          "summary": f"Unexpected local error ({type(exc).__name__})."}
            level = report.get("level")
            assistant = self.store.add_message(
                conversation_id, "assistant", report.get("answer") or "", "search", model=CODING_MODEL,
                status=report.get("status"), level=level, error=level == "error" and not report.get("answer"),
                elapsed_ms=int((time.monotonic() - started) * 1000), report=_report_for_storage(report))
            return {"user": user, "assistant": assistant, "conversation": self.store.summary(conversation_id)}
        finally:
            self._end(conversation_id, True)

    def _answer(self, history: list[dict[str, Any]], content: str, function: str,
                model: str) -> dict[str, Any]:
        ollama = self._ollama()
        if function == "general":
            invoke = lambda payload: ollama({**payload, "model": model})  # noqa: E731
            reply = chat.general_reply(history, content, invoke=invoke)
            if reply.ok:
                return {"content": reply.content, "status": "OK", "level": None}
            return {"content": reply.error, "status": "ERROR", "level": "error", "error": True}
        handler = {"search": chat.search_reply, "investigate": chat.investigate_reply,
                   "debug": chat.debug_reply}[function]
        report = handler(content, ollama)
        level = report.get("level")
        return {"content": report.get("answer") or "", "status": report.get("status"),
                "level": level, "error": level == "error" and not report.get("answer"),
                "report": _report_for_storage(report)}


# ---------------------------------------------------------------- HTTP

def _conversation_id(request: HTTPRequest) -> str:
    cid = request.path_params["cid"]
    if not _ID.match(cid):
        raise ApiError(404, "Chat not found.")
    return cid


MAX_LISTED_LOCATIONS = chat.code_locator.MAX_OTHER  # "Other candidates" per answer


def stored_location(store: ChatStore, conversation_id: str, message_id: int, n: int) -> dict[str, Any]:
    """Location n of the "Other candidates" stored with one Search Codebase answer of this chat.
    The path comes from the stored result, never from the request."""
    if not 1 <= n <= MAX_LISTED_LOCATIONS:
        raise ApiError(404, "Location not found.")
    conversation = store.get(conversation_id)
    if conversation is None:
        raise ApiError(404, "Chat not found.")
    message = next((m for m in conversation["messages"] if m["id"] == message_id), None)
    report = message.get("report") if message else None
    others = report.get("others") if type(report) is dict and report.get("search_mode") == "source_first" else None
    if (message is None or message["role"] != "assistant" or message["function"] != "search"
            or type(others) is not list or n > len(others) or type(others[n - 1]) is not dict):
        raise ApiError(404, "Location not found.")
    return others[n - 1]


MAX_SHOWN_EXCERPTS = chat.code_locator.MAX_EXCERPTS  # excerpts shown in one answer
SELECTION_KINDS = {"excerpts": "excerpt", "locations": "location"}


def stored_selection(store: ChatStore, conversation_id: str, message_id: int, kind: str, n: int) -> dict[str, Any]:
    """Excerpt n (shown in the answer) or location n ("Other candidates") of one stored Search
    Codebase answer of this chat; the path and lines come from the stored result only."""
    if kind == "location":
        return stored_location(store, conversation_id, message_id, n)
    if kind != "excerpt" or not 1 <= n <= MAX_SHOWN_EXCERPTS:
        raise ApiError(404, "Excerpt not found.")
    conversation = store.get(conversation_id)
    if conversation is None:
        raise ApiError(404, "Chat not found.")
    message = next((m for m in conversation["messages"] if m["id"] == message_id), None)
    report = message.get("report") if message else None
    context = report.get("context") if type(report) is dict and report.get("search_mode") == "source_first" else None
    if (message is None or message["role"] != "assistant" or message["function"] != "search"
            or type(context) is not list or n > len(context) or type(context[n - 1]) is not dict
            or context[n - 1].get("kind") != "retrieved_source"):
        raise ApiError(404, "Excerpt not found.")
    return context[n - 1]


async def _json_body(request: HTTPRequest) -> dict[str, Any]:
    if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
        raise ApiError(415, "Expected application/json.")
    body = await request.body()
    if len(body) > MAX_BODY_BYTES:
        raise ApiError(413, "Request too large.")
    try:
        data = json.loads(body or b"{}")
    except ValueError:
        raise ApiError(400, "Invalid JSON.") from None
    if type(data) is not dict:
        raise ApiError(400, "Expected a JSON object.")
    return data


def create_app(store: ChatStore | None = None, models: Any = None, invoke: Invoke | None = None,
               port: int = DEFAULT_PORT, static_dir: Path | None = WEB_DIST,
               extra_origins: tuple[str, ...] = (), agent_options: dict[str, Any] | None = None) -> Starlette:
    store = store or ChatStore()
    models = models or OllamaModels()
    turns = Turns(store, models, invoke)
    bridge = agent_bridge.AgentBridge(store, turns, **(agent_options or {}))
    same_origin = (f"http://127.0.0.1:{port}", f"http://localhost:{port}")
    allowed_origins = set(same_origin + DEV_ORIGINS + tuple(extra_origins))

    def agent_write_guard(request: HTTPRequest) -> None:
        """State-changing agent routes: a browser request from this interface only. Unlike the other routes,
        a MISSING Origin is refused too, and the custom header makes any other origin fail CORS preflight."""
        if (request.headers.get("origin") not in allowed_origins
                or request.headers.get("sec-fetch-site") not in (None, "same-origin")
                or request.headers.get("x-lcp-agent") != "1"):
            raise ApiError(403, "Cross-site or non-browser agent request refused.")

    def agent_session(request: HTTPRequest) -> str | None:
        sid = request.cookies.get(agent_bridge.COOKIE)
        return sid if type(sid) is str and 20 <= len(sid) <= 100 else None

    def bridged(fn, *args):
        try:
            return fn(*args)
        except agent_bridge.BridgeError as exc:
            raise ApiError(exc.status, exc.message) from None

    async def agent_status(request: HTTPRequest) -> Response:
        refresh = request.query_params.get("refresh") == "1"
        # probe=0: cheap check (active run, resources) without starting the sandboxed capability probe
        harness = (None if request.query_params.get("probe") == "0"
                   else await run_in_threadpool(bridge.harness_status, refresh))
        snap = await run_in_threadpool(models.snapshot, refresh)
        installed = any(m.get("name") == agent_bridge.AGENT_MODEL for m in snap.get("models", []))
        return JSONResponse({
            "ollama": {"ok": snap["ok"], "detail": snap["detail"]},
            "model": {"name": agent_bridge.AGENT_MODEL, "label": model_label(agent_bridge.AGENT_MODEL),
                      "installed": installed},
            "harness": harness, "resources": await run_in_threadpool(agent_bridge.resources),
            "workspace": agent_bridge.WORKSPACE_LABEL, "unavailable": AGENT_UNAVAILABLE,
            "limits": {"request_chars": agent_bridge.MAX_REQUEST_CHARS,
                       "approval_timeout_s": int(bridge.approval_timeout_s),
                       "run_timeout_s": agent_bridge.RUN_TIMEOUT_S},
            "busy": bool(turns.agent_active), "active_run": bridge.active_for(agent_session(request)),
        })

    async def agent_start(request: HTTPRequest) -> Response:
        agent_write_guard(request)
        body = await _json_body(request)
        cid = body.get("conversation_id")
        if type(cid) is not str or not _ID.match(cid):
            raise ApiError(404, "Chat not found.")
        session = agent_session(request) or secrets.token_urlsafe(32)
        run, token = await run_in_threadpool(bridged, bridge.start, cid, session, body.get("content"))
        response = JSONResponse({"run": run.view(), "token": token}, status_code=201)
        response.set_cookie(agent_bridge.COOKIE, session, path="/api/agent", httponly=True, samesite="strict")
        return response

    def run_id(request: HTTPRequest) -> str:
        rid = request.path_params["rid"]
        if not _ID.match(rid):
            raise ApiError(404, "This agent run is not available.")
        return rid

    async def agent_run(request: HTTPRequest) -> Response:
        return JSONResponse(bridged(bridge.get, run_id(request), agent_session(request)))

    async def agent_decision(request: HTTPRequest) -> Response:
        agent_write_guard(request)
        body = await _json_body(request)
        return JSONResponse(await run_in_threadpool(bridged, bridge.decide, run_id(request),
                                                    agent_session(request), body))

    async def agent_cancel(request: HTTPRequest) -> Response:
        agent_write_guard(request)
        await _json_body(request)
        return JSONResponse(await run_in_threadpool(bridged, bridge.cancel, run_id(request),
                                                    agent_session(request)))

    async def status(request: HTTPRequest) -> Response:
        snap = await run_in_threadpool(models.snapshot, request.query_params.get("refresh") == "1")
        return JSONResponse({
            "ollama": {"ok": snap["ok"], "detail": snap["detail"]},
            "models": snap["models"],
            "default_model": CODING_MODEL,
            "coding_model": CODING_MODEL,
            "coding_model_label": model_label(CODING_MODEL),
            "limits": LIMITS,
            "storage": str(store.path),
        })

    async def list_conversations(request: HTTPRequest) -> Response:
        return JSONResponse(await run_in_threadpool(store.list_conversations))

    async def create_conversation(request: HTTPRequest) -> Response:
        body = await _json_body(request)
        title = body.get("title", "")
        if type(title) is not str:
            raise ApiError(422, "Invalid title.")
        return JSONResponse(await run_in_threadpool(store.create, title), status_code=201)

    async def get_conversation(request: HTTPRequest) -> Response:
        found = await run_in_threadpool(store.get, _conversation_id(request))
        if found is None:
            raise ApiError(404, "Chat not found.")
        return JSONResponse(found)

    async def rename_conversation(request: HTTPRequest) -> Response:
        cid = _conversation_id(request)
        title = (await _json_body(request)).get("title")
        if type(title) is not str or not clean_title(title):
            raise ApiError(422, "Title cannot be empty.")
        renamed = await run_in_threadpool(store.rename, cid, title)
        if renamed is None:
            raise ApiError(404, "Chat not found.")
        return JSONResponse(renamed)

    async def delete_conversation(request: HTTPRequest) -> Response:
        if not await run_in_threadpool(store.delete, _conversation_id(request)):
            raise ApiError(404, "Chat not found.")
        return Response(status_code=204)

    async def send_message(request: HTTPRequest) -> Response:
        cid = _conversation_id(request)
        body = await _json_body(request)
        content, function, model = await run_in_threadpool(turns.validate, body)
        if not await run_in_threadpool(store.exists, cid):
            raise ApiError(404, "Chat not found.")
        return JSONResponse(await run_in_threadpool(turns.run, cid, content, function, model))

    async def view_location(request: HTTPRequest) -> Response:
        if request.headers.get("sec-fetch-site") == "cross-site":  # a source read: same-site only
            raise ApiError(403, "Cross-site request refused.")
        cid = _conversation_id(request)
        location = await run_in_threadpool(stored_location, store, cid, request.path_params["mid"],
                                           request.path_params["n"])
        return JSONResponse(await run_in_threadpool(chat.view_location, location))

    async def explain_selection(request: HTTPRequest) -> Response:
        cid = _conversation_id(request)
        kind = SELECTION_KINDS.get(request.path_params["kind"])
        if kind is None:
            raise ApiError(404, "Not found.")
        await _json_body(request)  # an empty JSON object; its contents are ignored (ids come from the path)
        if not await run_in_threadpool(store.exists, cid):
            raise ApiError(404, "Chat not found.")
        return JSONResponse(await run_in_threadpool(turns.explain, cid, request.path_params["mid"], kind,
                                                    request.path_params["n"]))

    async def api_error(request: HTTPRequest, exc: ApiError) -> Response:
        return JSONResponse({"error": exc.message}, status_code=exc.status)

    async def not_found(request: HTTPRequest, exc: Exception) -> Response:
        return JSONResponse({"error": "Not found."}, status_code=404)

    routes = [
        Route("/api/status", status, methods=["GET"]),
        Route("/api/conversations", list_conversations, methods=["GET"]),
        Route("/api/conversations", create_conversation, methods=["POST"]),
        Route("/api/conversations/{cid}", get_conversation, methods=["GET"]),
        Route("/api/conversations/{cid}", rename_conversation, methods=["PATCH"]),
        Route("/api/conversations/{cid}", delete_conversation, methods=["DELETE"]),
        Route("/api/conversations/{cid}/messages", send_message, methods=["POST"]),
        Route("/api/conversations/{cid}/messages/{mid:int}/locations/{n:int}", view_location, methods=["GET"]),
        Route("/api/conversations/{cid}/messages/{mid:int}/{kind}/{n:int}/explain", explain_selection,
              methods=["POST"]),
        Route("/api/agent/status", agent_status, methods=["GET"]),
        Route("/api/agent/runs", agent_start, methods=["POST"]),
        Route("/api/agent/runs/{rid}", agent_run, methods=["GET"]),
        Route("/api/agent/runs/{rid}/decision", agent_decision, methods=["POST"]),
        Route("/api/agent/runs/{rid}/cancel", agent_cancel, methods=["POST"]),
    ]
    if static_dir is not None and (static_dir / "index.html").is_file():
        routes.append(Mount("/", StaticFiles(directory=static_dir, html=True)))
    else:
        async def placeholder(request: HTTPRequest) -> Response:
            return HTMLResponse("<!doctype html><title>LocalCodePilot</title><p>The web interface "
                                "is not built yet. Run <code>npm run build</code> in <code>web/</code>, "
                                "or use the Vite dev server.</p>")
        routes.append(Route("/", placeholder, methods=["GET"]))

    @contextlib.asynccontextmanager
    async def lifespan(app):
        yield
        await run_in_threadpool(bridge.shutdown)  # deny pending approvals, stop every agent process tree

    app = Starlette(
        lifespan=lifespan,
        routes=routes,
        exception_handlers={ApiError: api_error, 404: not_found},
        middleware=[
            Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"]),
            Middleware(CORSMiddleware, allow_origins=sorted(DEV_ORIGINS + tuple(extra_origins)),
                       allow_methods=["GET", "POST", "PATCH", "DELETE"],
                       allow_headers=["Content-Type"]),
            Middleware(_Guard, allowed_origins=allowed_origins),
        ],
    )
    app.state.store, app.state.turns, app.state.agent = store, turns, bridge
    return app


CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data:; connect-src 'self'; font-src 'self'; object-src 'none'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class _Guard:
    """Rejects cross-site writes and adds security headers (pure ASGI middleware)."""

    def __init__(self, app, allowed_origins: set[str]):
        self.app, self.allowed = app, allowed_origins

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        if scope["method"] not in ("GET", "HEAD", "OPTIONS"):
            origin = headers.get("origin")
            if (origin is not None and origin not in self.allowed) or \
                    headers.get("sec-fetch-site") == "cross-site":
                response = JSONResponse({"error": "Cross-site request refused."}, status_code=403)
                return await response(scope, receive, send)

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                extra = [(b"x-content-type-options", b"nosniff"), (b"referrer-policy", b"no-referrer"),
                         (b"x-frame-options", b"DENY"), (b"content-security-policy", CSP.encode()),
                         (b"cache-control", b"no-store")]
                if scope["path"].startswith("/assets/"):
                    extra[-1] = (b"cache-control", b"public, max-age=31536000, immutable")
                message = {**message, "headers": list(message.get("headers", [])) + extra}
            await send(message)
        return await self.app(scope, receive, send_with_headers)
