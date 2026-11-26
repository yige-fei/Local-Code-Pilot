import type { ReactNode } from "react";
import type { AgentKind, AgentTrace, Message } from "../types";
import { CodeFrame } from "./CodeBlock";
import { Disclosure, Note, StatusLine } from "./Diagnostics";
import { Badge, PlainText, SourceLink, json, visible } from "./AgentText";

const KIND_LABEL: Record<AgentKind, string> = {
  direct: "Direct answer · unverified model output (Qwen) · no tool used · not fact-checked",
  clarification: "Clarification · nothing was run",
  mcp: "SamToolkit result · read-only MCP tool · explanation by Qwen, not fact-checked",
  wikipedia: "Wikipedia evidence · snippets quoted exactly · not verified or fact-checked",
  denied: "Denied · nothing was run",
  resource_stop: "Stopped · a local resource limit was reached",
  failed: "Stopped · no answer",
  cancelled: "Cancelled",
};

/** Who made the approval decision, in words (the bridge's decided_via). */
const DECIDED_BY: Record<string, string> = {
  user: " by you on the approval card",
  expired: " automatically because the approval card expired",
  cancelled: " because the request was cancelled",
  protocol_error: " by a safety check",
};

/** The harness rule that wrote the final text (clarification.py), else null (Qwen's own text or a tool answer).
 *  From the bridge's text_rule, or - for answers stored by an older bridge - from the agent-reported events. */
function harnessRule(t: AgentTrace): string | null {
  if (t.text_rule) return t.text_rule;
  const e = (t.reported?.events ?? []).find((x) => typeof x === "string" && /^(clarification|ask_refined):/.test(x));
  return e ? e.slice(e.indexOf(":") + 1, e.indexOf(":") + 65) : null;
}

/** The label states who wrote the text shown under it. */
function kindLabel(t: AgentTrace): string {
  if (t.kind === "clarification") {
    return harnessRule(t) ? "Clarification · fixed explanation from the harness, not Qwen · nothing was run"
      : "Clarification · question written by Qwen · nothing was run";
  }
  return KIND_LABEL[t.kind] ?? "AI Agent";
}

/** The SamToolkit output is shown once, in the answer; the trace then only refers to it. */
const outputShownAbove = (t: AgentTrace) => t.kind === "mcp" && t.reported?.tool_result?.structured != null;

function Label({ children }: { children: string }) {
  return <p className="mb-1 mt-0 text-xs font-semibold uppercase tracking-wide text-fg-subtle" data-testid="agent-kind">{children}</p>;
}

function Step({ n, title, kind, children }: { n: number; title: string; kind: "verified" | "reported" | "bridge"; children: ReactNode }) {
  return (
    <div className="mt-3 first:mt-1">
      <h4 className="m-0 text-xs font-semibold text-fg">{n}. {title}<Badge kind={kind} /></h4>
      <div className="mt-1 text-fg-muted">{children}</div>
    </div>
  );
}

const PROPOSABLE = new Set(["inspect_python", "inspect_csv", "wiki_search"]);

/** Qwen's decision when the validator stopped it (agent-reported; no card reached the supervisor). */
function blockedDecision(t: AgentTrace) {
  const d = t.reported?.decision, v = t.reported?.validation;
  if (t.verified.card || !d || !v?.outcome || v.outcome === "approved_for_review") return null;
  const tool = PROPOSABLE.has(d.action ?? "") ? d.action! : null;
  const target = tool === "wiki_search" ? JSON.stringify(d.query ?? "") : JSON.stringify(d.path ?? "");
  const verb = v.outcome === "rejected" ? "rejected" : "held back";
  const how = v.outcome === "rejected" ? "rejected it" : "held it back for clarification";
  const reasons = [...(v.structural_reasons ?? []), ...(v.intent_concerns ?? [])].join(", ");
  return { tool, target, how, verb, reasons, action: d.action ?? "" };
}

function summary(t: AgentTrace): { level: "success" | "info" | "warning"; text: string } | null {
  const r = t.reported;
  const searches = t.verified.result?.searches ?? 0;
  const mcp = r?.mcp_executions ?? 0;
  if (t.verified.approval?.decision === "approve") {
    return { level: "info", text: `Approved by you (recorded by the supervisor). ${mcp} SamToolkit call${mcp === 1 ? "" : "s"} reported by the agent · ${searches} Wikipedia search${searches === 1 ? "" : "es"} recorded by the supervisor.` };
  }
  if (t.verified.card) {
    const why = { user: "You denied it", expired: "The approval expired and was denied",
      cancelled: "The request was cancelled", protocol_error: "A safety check stopped the request" }[t.bridge.decided_via ?? ""]
      ?? "It was not approved";
    return { level: "warning", text: `${why}. No tool was run and no search was made.` };
  }
  // A specific harness explanation already says what went wrong and that nothing ran (the label says so too);
  // Qwen's proposal and the validator's reason stay in the trace (steps 2-4). Only the generic text gets a summary.
  const rule = harnessRule(t);
  if (rule && rule !== "generic") return null;
  const b = blockedDecision(t);
  if (b?.tool) {  // Qwen DID propose an action: say so, and that only the validator stopped it
    return { level: "warning", text: `Qwen proposed ${visible(b.tool)} on ${visible(b.target)}, but the validator ${b.how}, so no approval card was shown. Nothing was run and no search was made.` };
  }
  if (b) {
    return { level: "warning", text: `The validator ${b.verb} Qwen's "${visible(b.action)}" decision${b.reasons ? ` (${visible(b.reasons)})` : ""}, so nothing was run.` };
  }
  return { level: "info", text: "No tool was proposed, so nothing was run." };
}

/** Wikipedia results exactly as the supervisor's search worker returned them. */
function Sources({ t }: { t: AgentTrace }) {
  const rows = t.verified.search?.results ?? [];
  if (!rows.length) return null;
  return (
    <div className="mt-3" data-testid="agent-sources">
      <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-fg-subtle">
        Wikipedia results · retrieved after your approval · untrusted, not fact-checked
      </p>
      <ol className="m-0 space-y-2 pl-5">
        {rows.map((r, i) => (
          <li key={i} className="text-[13px]">
            <PlainText text={r.title} className="font-medium" />
            <SourceLink url={r.url} />
            <PlainText text={`“${r.snippet}”`} className="text-fg-muted" />
          </li>
        ))}
      </ol>
      <p className="mb-0 mt-1 text-xs text-fg-subtle">Snippets are short search-result fragments (CC BY-SA 4.0), not
        full articles. A listed source does not prove any statement.</p>
    </div>
  );
}

function Trace({ t }: { t: AgentTrace }) {
  const r = t.reported;
  const v = r?.validation;
  const card = t.verified.card;
  const search = t.verified.search;
  const tr = r?.tool_result;
  return (
    <Disclosure title="Agent trace" hint="supervisor-verified and agent-reported steps">
      <Step n={1} title="Your question" kind="bridge"><PlainText text={t.request} /></Step>
      <Step n={2} title="Qwen's structured decision" kind="reported">
        {r?.decision ? <CodeFrame language="json" text={json(r.decision)} maxHeight={200} /> : <p className="m-0">Not reported.</p>}
      </Step>
      <Step n={3} title="Validator outcome" kind="reported">
        {v ? (
          <>
            <p className="m-0 font-mono text-xs">{visible(v.outcome)} · action {visible(v.action)}</p>
            {!!(v.structural_reasons?.length || v.intent_concerns?.length) && (
              <p className="m-0 font-mono text-xs">{visible([...(v.structural_reasons ?? []), ...(v.intent_concerns ?? [])].join(", "))}</p>
            )}
          </>
        ) : <p className="m-0">Not reported.</p>}
      </Step>
      <Step n={4} title="Proposed action (checked by the supervisor)" kind="verified">
        {card ? (
          <p className="m-0 font-mono text-xs">{visible(card.tool)} {visible(JSON.stringify(card.arguments))} · code {visible(card.approval_code)}</p>
        ) : <p className="m-0">{t.verified.card_refused ? `Refused by the supervisor (${visible(t.verified.card_refused)}).`
          : blockedDecision(t)?.tool ? `No approval card: Qwen's proposal (${visible(blockedDecision(t)!.tool!)} ${visible(blockedDecision(t)!.target)}) was ${blockedDecision(t)!.verb} by the validator (${visible(blockedDecision(t)!.reasons || "no reason given")}) before it reached the supervisor (agent-reported).`
          : blockedDecision(t) ? `No tool was proposed. The validator ${blockedDecision(t)!.verb} Qwen's "${visible(blockedDecision(t)!.action)}" decision (${visible(blockedDecision(t)!.reasons || "no reason given")}).`
          : "No tool was proposed."}</p>}
      </Step>
      <Step n={5} title="Approval decision" kind="verified">
        {t.verified.approval ? (
          <p className="m-0">{t.verified.approval.decision === "approve" ? "Approved" : "Denied"}
            {DECIDED_BY[t.bridge.decided_via ?? ""] ?? ""} · recorded by the supervisor</p>
        ) : <p className="m-0">{card ? `No decision recorded${DECIDED_BY[t.bridge.decided_via ?? ""] ?? ""}.` : "Not needed."}</p>}
      </Step>
      <Step n={6} title="Execution result" kind={search ? "verified" : "reported"}>
        {search ? (
          <p className="m-0 font-mono text-xs">Wikipedia search: {visible(search.status)} · HTTP {visible(search.http_status ?? "–")} ·
            {" "}{visible(search.requests ?? 0)} request · {search.results.length} results{search.reason ? ` · ${visible(search.reason)}` : ""}</p>
        ) : tr ? (
          <>
            <p className="m-0 font-mono text-xs">{visible(tr.tool)}: {visible(tr.status)}{tr.exception ? ` (${visible(tr.exception)})` : ""}
              {outputShownAbove(t) ? " · output shown above" : ""}</p>
            {tr.structured != null && !outputShownAbove(t) && <CodeFrame language="json" text={json(tr.structured)} maxHeight={260} />}
          </>
        ) : <p className="m-0">Nothing was executed.</p>}
      </Step>
      <Step n={7} title="Final response" kind="reported">
        <p className="m-0 font-mono text-xs">
          {visible(t.kind)} · tool calls {r?.tool_calls_made ?? 0} · SamToolkit executions {r?.mcp_executions ?? 0} ·
          search hand-offs {r?.search_handoffs ?? 0}{r?.seconds_to_decision != null ? ` · decided in ${r.seconds_to_decision} s` : ""}
        </p>
        {harnessRule(t) ? (
          <>
            <p className="m-0 text-xs" data-testid="final-attribution">Final text: a fixed explanation from the harness (rule {visible(harnessRule(t)!)}), not written by Qwen.</p>
            {r?.decision?.action === "ask" && !!r.decision.message && (
              <p className="m-0 text-xs">Qwen's own question (replaced, not shown above): <span className="font-mono">{visible(JSON.stringify(r.decision.message))}</span></p>
            )}
          </>
        ) : t.kind === "direct" ? <p className="m-0 text-xs" data-testid="final-attribution">Final text: written by Qwen. Unverified model output, not checked against any source.</p>
          : t.kind === "clarification" && <p className="m-0 text-xs" data-testid="final-attribution">Final text: a question written by Qwen.</p>}
        {!!r?.events?.length && <p className="m-0 break-words font-mono text-xs text-fg-subtle">{visible(r.events.join(" → "))}</p>}
        {r?.disk_free_gib && <p className="m-0 font-mono text-xs text-fg-subtle">disk free {visible(r.disk_free_gib.join(" → "))} GiB · memory pressure {visible((r.memory_pressure_level ?? []).join(" → "))}</p>}
      </Step>
      <Step n={8} title="Supervisor result" kind="verified">
        <p className="m-0 font-mono text-xs">
          {t.verified.result ? `ended ${visible(t.verified.result.ended)} · agent exit ${visible(t.verified.result.agent_exit)} · approvals asked ${visible(t.verified.result.approval_requests)} · searches ${visible(t.verified.result.searches)}`
            : "No result recorded."}{` · ${t.bridge.elapsed_s} s`}
        </p>
        {!!t.bridge.problems.length && <p className="m-0 text-warning">{visible(t.bridge.problems.join("; "))}</p>}
      </Step>
    </Disclosure>
  );
}

/** An AI Agent answer: labelled by how it was produced, shown as plain text, with its trace. */
export function AgentAnswer({ message }: { message: Message }) {
  const t = message.report?.agent_run;
  if (!t) return <PlainText text={message.content} />;
  const s = summary(t);
  // Notes from an older bridge repeated the harness's own explanation; they are shown only under Qwen's text.
  const notices = harnessRule(t) ? [] : t.notices ?? [];
  return (
    <div data-testid="agent-answer">
      <Label>{kindLabel(t)}</Label>
      {message.error ? <p className="m-0 text-danger" role="alert">{visible(message.content)}</p> : <PlainText text={message.content} />}
      {!!notices.length && (
        <div data-testid="agent-notices">
          {notices.map((n, i) => <StatusLine key={i} level="info">{visible(n)}</StatusLine>)}
        </div>
      )}
      <Sources t={t} />
      {outputShownAbove(t) && (
        <div className="mt-3">
          <p className="mb-0 text-xs font-semibold uppercase tracking-wide text-fg-subtle">SamToolkit output · as reported by the agent · file content is untrusted</p>
          <CodeFrame language="json" text={json(t.reported?.tool_result?.structured)} maxHeight={260} />
        </div>
      )}
      {t.kind === "resource_stop" && <Note>The agent stopped before calling the model again because free disk or memory ran low.</Note>}
      {s && <StatusLine level={s.level}>{s.text}</StatusLine>}
      <Trace t={t} />
    </div>
  );
}
