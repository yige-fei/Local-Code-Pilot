import { useState, type FormEvent, type ReactNode } from "react";
import type { AgentCard, AgentRunView } from "../types";
import { Note } from "./Diagnostics";
import { ShieldIcon } from "./Icons";
import { Thinking } from "./MessageItem";
import { visible } from "./AgentText";

function Field({ label, children, mono = true }: { label: string; children: ReactNode; mono?: boolean }) {
  return (
    <div className="grid gap-0.5 py-1 sm:grid-cols-[150px_minmax(0,1fr)] sm:gap-3">
      <dt className="text-xs text-fg-subtle">{label}</dt>
      <dd className={`m-0 whitespace-pre-wrap break-words ${mono ? "font-mono text-[12.5px]" : "text-[13px]"}`}>{children}</dd>
    </div>
  );
}

function Operation({ card }: { card: AgentCard }) {
  if (card.tool === "wiki_search") {
    const s = card.search_spec ?? {};
    return (
      <>
        <Field label="Tool">wiki_search · Wikipedia search (this request leaves your computer)</Field>
        <Field label="Search query">{visible(JSON.stringify(card.arguments.query ?? ""))} (sent exactly as shown)</Field>
        <Field label="Provider">{visible(s.provider)}</Field>
        <Field label="Host">{visible(`${s.method ?? "GET"} ${s.endpoint ?? s.hostname ?? ""}`)}</Field>
        <Field label="User-Agent">{visible(s.user_agent)}</Field>
        <Field label="Limits">{`max ${s.max_results} results · timeout ${s.timeout_s} s · retries ${s.retries} · redirects ${s.redirects}`}</Field>
        <Field label="Fixed parameters">{visible(JSON.stringify(s.params ?? {}))}</Field>
        <Field label="Sent outside" mono={false}>{visible(s.transmitted)}</Field>
      </>
    );
  }
  return (
    <>
      <Field label="Tool">{visible(card.tool)} · read-only SamToolkit MCP tool (local)</Field>
      <Field label="Arguments">{visible(JSON.stringify(card.arguments))}</Field>
      <Field label="Workspace">{visible(card.workspace)}</Field>
    </>
  );
}

/** The exact operation the supervisor checked, with an explicit decision. Approve needs the typed code. */
export function ApprovalCard({ run, canDecide, onDecide, onCancel }: {
  run: AgentRunView; canDecide: boolean;
  onDecide: (decision: "approve" | "deny", code: string) => Promise<void>; onCancel: () => Promise<void>;
}) {
  const card = run.card!;
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const matches = code.trim().toUpperCase() === card.approval_code;
  const act = async (fn: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    try { await fn(); } catch (e) { setError(e instanceof Error ? e.message : "The request failed."); }
    finally { setBusy(false); }
  };
  const approve = (e?: FormEvent) => {
    e?.preventDefault();
    if (matches && canDecide && !busy) act(() => onDecide("approve", card.approval_code));
  };
  return (
    <section className="rounded-2xl border border-line-strong bg-surface p-4" data-testid="approval-card"
      aria-label="Approval required">
      <h3 className="m-0 flex items-center gap-2 text-sm font-semibold">
        <ShieldIcon size={17} className="text-warning" /> Approval required · nothing has run yet
      </h3>
      <p className="mb-2 mt-1 text-[13px] text-fg-muted">
        The supervisor checked this card. If you approve, it runs exactly this operation once; if you deny, cancel
        or let it expire, nothing runs.
      </p>
      <dl className="m-0 rounded-xl bg-muted px-3 py-1.5">
        <Operation card={card} />
        <Field label="You wrote" mono={false}>{visible(card.user_reference)}</Field>
        <Field label="Request" mono={false}>{visible(card.request)}</Field>
        <Field label="Proposal id">{visible(card.proposal_id)}</Field>
        <Field label="Approval code"><span className="text-[15px] font-semibold tracking-widest" data-testid="approval-code">{visible(card.approval_code)}</span></Field>
      </dl>
      {canDecide ? (
        <form onSubmit={approve} className="mt-3 flex flex-wrap items-center gap-2">
          <label htmlFor={`code-${run.run_id}`} className="text-xs text-fg-muted">Type the approval code to approve</label>
          <input id={`code-${run.run_id}`} value={code} onChange={(e) => setCode(e.target.value)} maxLength={8}
            autoComplete="off" spellCheck={false} inputMode="text" data-testid="approval-input"
            className="h-8 w-28 rounded-lg border border-line-strong bg-bg px-2 font-mono text-sm uppercase tracking-widest outline-none focus:border-fg-subtle" />
          <button type="submit" disabled={!matches || busy}
            className="h-8 rounded-lg bg-fg px-3 text-xs font-medium text-bg disabled:cursor-not-allowed disabled:opacity-30">
            Approve
          </button>
          <button type="button" onClick={() => act(() => onDecide("deny", ""))} disabled={busy}
            className="h-8 rounded-lg border border-line px-3 text-xs font-medium hover:bg-muted disabled:opacity-50">
            Deny
          </button>
          <button type="button" onClick={() => act(onCancel)} disabled={busy}
            className="h-8 rounded-lg px-3 text-xs font-medium text-fg-muted hover:bg-muted disabled:opacity-50">
            Cancel request
          </button>
        </form>
      ) : (
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <p className="m-0 text-xs text-fg-muted">This request was started in another tab or before this page was
            reloaded in a new tab, so it cannot be approved here. You can cancel it.</p>
          <button type="button" onClick={() => act(onCancel)} disabled={busy}
            className="h-8 rounded-lg border border-line px-3 text-xs font-medium hover:bg-muted disabled:opacity-50">
            Cancel request
          </button>
        </div>
      )}
      {run.approval_expires_in_s != null && (
        <p className="mb-0 mt-2 text-xs text-fg-subtle">Expires in about {run.approval_expires_in_s} s (then denied).</p>
      )}
      {error && <Note>{error}</Note>}
    </section>
  );
}

/** Progress of an AI Agent request that is not waiting for approval, with Cancel. */
export function AgentProgress({ run, startedAt, onCancel }: {
  run: AgentRunView; startedAt: number; onCancel: () => Promise<void>;
}) {
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  return (
    <div data-testid="agent-progress">
      <div className="flex flex-wrap items-center gap-3">
        <Thinking label={run.state_text} startedAt={startedAt} />
        {!run.finished && run.state !== "stopping" && (
          <button type="button" disabled={busy}
            onClick={async () => {
              setBusy(true);
              try { await onCancel(); } catch (e) { setError(e instanceof Error ? e.message : "Cancel failed."); }
              finally { setBusy(false); }
            }}
            className="h-7 rounded-md px-2 text-xs text-fg-muted hover:bg-muted-strong hover:text-fg disabled:opacity-50">
            Cancel
          </button>
        )}
      </div>
      {error && <Note>{error}</Note>}
    </div>
  );
}
