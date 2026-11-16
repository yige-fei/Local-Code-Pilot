import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, ApiError } from "./api";
import type { Conversation, ExplainHandler, FunctionId, Message, SelectionKind, Status } from "./types";
import { functionInfo } from "./lib/functions";
import { usePersistentState } from "./lib/usePersistentState";
import { Composer } from "./components/Composer";
import { ConfirmDelete } from "./components/ConfirmDialog";
import { AlertIcon, ComposeIcon, LogoMark, MenuIcon, RetryIcon, SidebarIcon } from "./components/Icons";
import { MessageItem, modelName, Thinking } from "./components/MessageItem";
import { Sidebar } from "./components/Sidebar";

interface Pending { content: string; fn: FunctionId; model: string; startedAt: number; label?: string }
interface Failure { message: string; content: string; fn: FunctionId; model: string }

const TRACEBACK_CUE = /Traceback \(most recent call last\):|^\s*File "[^"\n]+", line \d+/m;
const idFromHash = () => /^#\/c\/([0-9a-f]{32})$/.exec(window.location.hash)?.[1] ?? null;
const NEW = "new";

export default function App() {
  const [status, setStatus] = useState<Status | null>(null);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [listLoading, setListLoading] = useState(true);
  const [activeId, setActiveId] = useState<string | null>(idFromHash);
  const [messages, setMessages] = useState<Record<string, Message[]>>({});
  const [loadError, setLoadError] = useState<string | null>(null);
  const [pending, setPending] = useState<Record<string, Pending>>({});
  const [failures, setFailures] = useState<Record<string, Failure>>({});
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const [fn, setFn] = usePersistentState<FunctionId>("lcp.function", "general");
  const [chatModel, setChatModel] = usePersistentState<string>("lcp.model", "");
  const [sidebarOpen, setSidebarOpen] = usePersistentState<boolean>("lcp.sidebar", true);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [toDelete, setToDelete] = useState<Conversation | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const scroller = useRef<HTMLDivElement>(null);

  // ---------- server state
  const refreshStatus = useCallback(async (refresh = false) => {
    try { setStatus(await api.status(refresh)); }
    catch (e) {
      setStatus((s) => ({ ...(s ?? { models: [], default_model: "", coding_model: "", coding_model_label: "", limits: { general: 4000, search: 500, investigate: 500, debug: 12000 }, storage: "" }),
        ollama: { ok: false, detail: e instanceof ApiError ? e.message : "Cannot reach the server." } }));
    }
  }, []);

  useEffect(() => {
    refreshStatus();
    const timer = window.setInterval(() => document.visibilityState === "visible" && refreshStatus(), 30000);
    return () => window.clearInterval(timer);
  }, [refreshStatus]);

  useEffect(() => {
    api.conversations().then(setConversations).catch((e) => setNotice(e.message)).finally(() => setListLoading(false));
  }, []);

  useEffect(() => {
    const onHash = () => setActiveId(idFromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {  // load a conversation the first time it is opened
    setLoadError(null);
    if (!activeId || messages[activeId]) return;
    api.get(activeId)
      .then((c) => setMessages((m) => ({ ...m, [c.id]: c.messages })))
      .catch((e) => setLoadError(e instanceof ApiError && e.status === 404 ? "This chat no longer exists." : e.message));
  }, [activeId, messages]);

  // ---------- selection
  const models = useMemo(() => status?.models ?? [], [status]);
  const supported = models.filter((m) => m.supported);
  const effectiveModel = fn === "general"
    ? (supported.find((m) => m.name === chatModel)?.name ?? status?.default_model ?? "")
    : status?.coding_model ?? "";
  const modelLabel = modelName(effectiveModel, models) || "Local model";

  const open = (id: string | null) => {
    window.location.hash = id ? `#/c/${id}` : "";
    if (!id && window.location.hash) history.replaceState(null, "", window.location.pathname);
    setActiveId(id);
    setDrawerOpen(false);
  };

  // ---------- sending
  const key = activeId ?? NEW;
  const draft = drafts[key] ?? "";
  const setDraft = (value: string) => setDrafts((d) => ({ ...d, [key]: value }));

  const send = async (content: string, sendFn: FunctionId, model: string, retrying = false) => {
    let id = activeId;
    if (!retrying) setDrafts((d) => ({ ...d, [key]: "" }));
    try {
      if (!id) {
        const created = await api.create();
        id = created.id;
        // Show a provisional title at once; the server's title replaces it with the reply.
        const firstLine = content.split("\n").map((l) => l.trim()).find(Boolean) ?? "New chat";
        const provisional = { ...created, title: firstLine.length > 60 ? `${firstLine.slice(0, 57)}…` : firstLine };
        setConversations((list) => [provisional, ...list]);
        setMessages((m) => ({ ...m, [created.id]: [] }));
        window.location.hash = `#/c/${created.id}`;
        setActiveId(created.id);
      }
    } catch (e) {
      setDrafts((d) => ({ ...d, [key]: content }));
      setNotice(e instanceof Error ? e.message : "Could not create a chat.");
      return;
    }
    const cid = id;
    setFailures(({ [cid]: _, ...rest }) => rest);
    setPending((p) => ({ ...p, [cid]: { content, fn: sendFn, model, startedAt: Date.now() } }));
    try {
      const result = await api.send(cid, content, sendFn, model);
      setMessages((m) => ({ ...m, [cid]: [...(m[cid] ?? []), result.user, result.assistant] }));
      setConversations((list) => [result.conversation, ...list.filter((c) => c.id !== cid)]);
      if (result.assistant.status === "ERROR" || result.assistant.status === "LOCAL_OLLAMA_ERROR") refreshStatus(true);
    } catch (e) {
      // Nothing is lost: reload what the server stored, and offer the text back.
      const message = e instanceof Error ? e.message : "The request failed.";
      setFailures((f) => ({ ...f, [cid]: { message, content, fn: sendFn, model } }));
      api.get(cid).then((c) => setMessages((m) => ({ ...m, [cid]: c.messages }))).catch(() => undefined);
    } finally {
      setPending(({ [cid]: _, ...rest }) => rest);
    }
  };

  // Explain Selected Code: one request with stored ids; never goes through send(), so no search runs.
  const pendingRef = useRef(pending);
  pendingRef.current = pending;
  const explain = useCallback(async (cid: string, messageId: number, kind: SelectionKind, n: number, label: string) => {
    if (pendingRef.current[cid]) throw new Error("This chat is still waiting for an answer.");
    setFailures(({ [cid]: _, ...rest }) => rest);
    setPending((p) => ({ ...p, [cid]: { content: label, fn: "search", model: "", startedAt: Date.now(),
      label: "Qwen is explaining the selected code" } }));
    try {
      const result = await api.explain(cid, messageId, kind, n);
      setMessages((m) => ({ ...m, [cid]: [...(m[cid] ?? []), result.user, result.assistant] }));
      setConversations((list) => [result.conversation, ...list.filter((c) => c.id !== cid)]);
      if (result.assistant.status === "LOCAL_OLLAMA_ERROR") refreshStatus(true);
    } catch (e) {
      if (!(e instanceof ApiError && e.status === 409)) {  // a refusal stores nothing; otherwise resync
        api.get(cid).then((c) => setMessages((m) => ({ ...m, [cid]: c.messages }))).catch(() => undefined);
      }
      throw e;
    } finally {
      setPending(({ [cid]: _, ...rest }) => rest);
    }
  }, [refreshStatus]);
  const onExplain = useMemo<ExplainHandler | undefined>(
    () => (activeId ? (messageId, kind, n, label) => explain(activeId, messageId, kind, n, label) : undefined),
    [activeId, explain]);

  const submit = () => {
    if (!draft.trim() || (activeId && pending[activeId])) return;
    send(draft, fn, effectiveModel);
  };

  // ---------- conversation actions
  const rename = async (id: string, title: string) => {
    try {
      const updated = await api.rename(id, title);
      setConversations((list) => list.map((c) => (c.id === id ? updated : c)));
    } catch (e) { setNotice(e instanceof Error ? e.message : "Rename failed."); }
  };
  const remove = async (conversation: Conversation) => {
    try {
      await api.remove(conversation.id);
      setConversations((list) => list.filter((c) => c.id !== conversation.id));
      setMessages(({ [conversation.id]: _, ...rest }) => rest);
      if (activeId === conversation.id) open(null);
    } catch (e) { setNotice(e instanceof Error ? e.message : "Delete failed."); }
  };

  // ---------- layout effects
  const current = activeId ? messages[activeId] : [];
  const currentPending = activeId ? pending[activeId] : undefined;
  const failure = activeId ? failures[activeId] : undefined;
  const lastCount = current?.length ?? 0;

  useEffect(() => {  // keep the newest message in view
    const el = scroller.current;
    if (el) el.scrollTo({ top: el.scrollHeight });
  }, [activeId, lastCount, currentPending, failure]);

  useEffect(() => {
    if (!drawerOpen) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setDrawerOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [drawerOpen]);

  useEffect(() => {
    if (!notice) return;
    const timer = window.setTimeout(() => setNotice(null), 6000);
    return () => window.clearTimeout(timer);
  }, [notice]);

  const empty = !activeId || (current && current.length === 0 && !currentPending && !failure);
  const tracebackHint = fn !== "debug" && TRACEBACK_CUE.test(draft)
    ? "This looks like a Python traceback. Choose Debug traceback from the + menu to analyse it." : null;
  const title = conversations.find((c) => c.id === activeId)?.title;
  const lastAssistantError = current?.length && current[current.length - 1].role === "assistant"
    && current[current.length - 1].error ? current[current.length - 1] : null;
  const lastUser = [...(current ?? [])].reverse().find((m) => m.role === "user");

  const sidebar = (
    <Sidebar conversations={conversations} activeId={activeId} pendingIds={new Set(Object.keys(pending))}
      storage={status?.storage} loading={listLoading} onNew={() => open(null)} onSelect={open}
      onRename={rename} onDelete={setToDelete}
      onClose={() => (drawerOpen ? setDrawerOpen(false) : setSidebarOpen(false))} />
  );

  const composer = (
    <Composer value={draft} onChange={setDraft} onSubmit={submit} busy={!!currentPending}
      fn={fn} model={effectiveModel} modelLabel={modelLabel} status={status}
      onFunction={setFn} onModel={setChatModel} autoFocus hint={tracebackHint} />
  );

  return (
    <div className="flex h-dvh overflow-hidden bg-bg text-fg">
      {/* Desktop sidebar */}
      {sidebarOpen && <div className="hidden shrink-0 border-r border-line md:block">{sidebar}</div>}

      {/* Mobile drawer */}
      {drawerOpen && (
        <div className="fixed inset-0 z-40 md:hidden" role="dialog" aria-modal="true" aria-label="Chats">
          <div className="absolute inset-0 bg-[var(--overlay)]" onClick={() => setDrawerOpen(false)} />
          <div className="absolute inset-y-0 left-0 max-w-[85vw] shadow-pop">{sidebar}</div>
        </div>
      )}

      <main className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 shrink-0 items-center gap-1 px-2 sm:px-3">
          <button type="button" onClick={() => setDrawerOpen(true)} aria-label="Open chats"
            className="flex h-9 w-9 items-center justify-center rounded-lg text-fg-muted hover:bg-muted hover:text-fg md:hidden">
            <MenuIcon size={20} />
          </button>
          {!sidebarOpen && (
            <button type="button" onClick={() => setSidebarOpen(true)} aria-label="Open sidebar"
              className="hidden h-9 w-9 items-center justify-center rounded-lg text-fg-muted hover:bg-muted hover:text-fg md:flex">
              <SidebarIcon size={18} />
            </button>
          )}
          <span className={`flex items-center gap-2 px-1 font-semibold tracking-tight ${sidebarOpen ? "md:hidden" : ""}`}>
            <LogoMark size={22} /> <span className="hidden min-[380px]:inline">LocalCodePilot</span>
          </span>
          {title && <span className="hidden min-w-0 truncate px-2 text-sm text-fg-muted lg:block">{title}</span>}
          <div className="ml-auto flex items-center gap-1">
            <button type="button" onClick={() => refreshStatus(true)}
              title={status ? `${status.ollama.detail} Click to check again.` : "Checking local Ollama…"}
              className="flex h-8 max-w-[52vw] items-center gap-2 rounded-full px-3 text-xs text-fg-muted hover:bg-muted">
              <span className={`h-2 w-2 shrink-0 rounded-full ${!status ? "bg-fg-subtle" : status.ollama.ok ? "bg-success" : "bg-danger"}`} />
              <span className="truncate">
                {!status ? "Checking…" : status.ollama.ok
                  ? <>Local<span className="hidden sm:inline"> · {modelLabel}</span></> : "Ollama unavailable"}
              </span>
            </button>
            {(activeId || !sidebarOpen) && (
              <button type="button" onClick={() => open(null)} aria-label="New chat"
                className={`h-9 w-9 items-center justify-center rounded-lg text-fg-muted hover:bg-muted hover:text-fg ${sidebarOpen ? "flex md:hidden" : "flex"}`}>
                <ComposeIcon size={18} />
              </button>
            )}
          </div>
        </header>

        {status && !status.ollama.ok && (
          <div className="mx-auto w-full max-w-3xl px-4 pb-2 sm:px-6">
            <p className="flex items-start gap-2 rounded-xl border border-line bg-danger-bg px-3 py-2 text-[13px] text-danger" role="status">
              <AlertIcon size={15} className="mt-0.5 shrink-0" />
              <span>{status.ollama.detail} Your chats are still available.</span>
            </p>
          </div>
        )}

        {empty && !loadError ? (
          <div className="flex flex-1 flex-col items-center justify-center overflow-y-auto px-4 pb-[12vh]">
            <div className="w-full max-w-3xl">
              <h1 className="mb-2 text-center text-[28px] font-semibold tracking-tight">What are we working on?</h1>
              <p className="mb-8 text-center text-fg-muted">
                Chat with a local model, search this repository, or paste a traceback.
              </p>
              {composer}
              <p className="mt-3 text-center text-xs text-fg-subtle">{functionInfo(fn).description}</p>
            </div>
          </div>
        ) : (
          <>
            <div ref={scroller} className="min-h-0 flex-1 overflow-y-auto" aria-live="polite">
              <div className="mx-auto w-full max-w-3xl space-y-8 px-4 pb-8 pt-4 sm:px-6">
                {loadError && <p className="py-12 text-center text-fg-muted">{loadError}</p>}
                {!current && !loadError && <p className="py-12 text-center text-sm text-fg-subtle">Loading chat…</p>}
                {current?.map((m) => (
                  <MessageItem key={m.id} message={m} models={models} conversationId={activeId ?? undefined}
                    onExplain={onExplain} busy={!!currentPending}
                    onRetry={m === lastAssistantError && lastUser && !currentPending && !lastUser.report?.explain_request
                      ? () => send(lastUser.content, lastUser.function, m.model ?? effectiveModel, true) : undefined} />
                ))}
                {currentPending && (
                  <>
                    <div className="flex justify-end">
                      <div className="max-w-[85%] rounded-2xl bg-muted px-4 py-2.5 opacity-70">
                        <p className="m-0 line-clamp-6 whitespace-pre-wrap break-words">{currentPending.content}</p>
                      </div>
                    </div>
                    <Thinking startedAt={currentPending.startedAt}
                      label={currentPending.label ?? (currentPending.fn === "general" ? `${modelName(currentPending.model, models)} is answering`
                        : `${functionInfo(currentPending.fn).label} in progress`)} />
                  </>
                )}
                {failure && !currentPending && (
                  <div className="rounded-xl border border-line px-4 py-3 text-sm" role="alert">
                    <p className="flex items-start gap-2 text-danger"><AlertIcon size={16} className="mt-0.5 shrink-0" />
                      <span>Not sent: {failure.message}</span></p>
                    <div className="mt-2 flex gap-2 pl-6">
                      <button type="button" onClick={() => send(failure.content, failure.fn, failure.model, true)}
                        className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line px-3 text-xs font-medium hover:bg-muted">
                        <RetryIcon size={14} /> Try again
                      </button>
                      <button type="button" onClick={() => { setDraft(failure.content); setFailures(({ [activeId!]: _, ...r }) => r); }}
                        className="h-8 rounded-lg px-3 text-xs font-medium text-fg-muted hover:bg-muted">Edit message</button>
                    </div>
                  </div>
                )}
              </div>
            </div>
            <div className="shrink-0 px-3 pb-3 pt-1 sm:px-6 sm:pb-4">
              <div className="mx-auto w-full max-w-3xl">
                {composer}
                <p className="mt-2 text-center text-[11px] text-fg-subtle">
                  Local answers can be wrong. Nothing is run or edited.
                </p>
              </div>
            </div>
          </>
        )}
      </main>

      {notice && (
        <div role="status" className="fixed bottom-24 left-1/2 z-50 -translate-x-1/2 rounded-lg border border-line bg-surface px-4 py-2 text-sm shadow-pop">
          {notice}
        </div>
      )}
      <ConfirmDelete title={toDelete?.title ?? ""} open={!!toDelete} onOpenChange={(o) => !o && setToDelete(null)}
        onConfirm={() => { if (toDelete) remove(toDelete); setToDelete(null); }} />
    </div>
  );
}
