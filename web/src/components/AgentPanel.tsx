import type { ReactNode } from "react";
import type { AgentStatus } from "../types";
import { Disclosure, Note } from "./Diagnostics";
import { visible } from "./AgentText";

function Row({ label, children, tone }: { label: string; children: ReactNode; tone?: "ok" | "warn" | "bad" }) {
  const dot = tone === "ok" ? "bg-success" : tone === "warn" ? "bg-warning" : tone === "bad" ? "bg-danger" : "bg-fg-subtle";
  return (
    <div className="flex gap-3 py-1.5">
      <span className={`mt-1.5 h-2 w-2 shrink-0 rounded-full ${dot}`} aria-hidden="true" />
      <div className="min-w-0">
        <p className="m-0 font-medium text-fg">{label}</p>
        <div className="text-fg-muted">{children}</div>
      </div>
    </div>
  );
}

/** Compact, collapsible status of the AI Agent's capabilities (closed by default). */
export function AgentPanel({ status, onRefresh, refreshing }: {
  status: AgentStatus | null; onRefresh: () => void; refreshing: boolean;
}) {
  if (!status) {
    return <p className="mt-2 px-3 text-xs text-fg-subtle" role="status">Checking the AI Agent…</p>;
  }
  const h = status.harness;
  const probe = h?.agent_probe;
  const wiki = h?.wikipedia;
  const tools = probe?.mcp?.tools ?? [];
  const ready = status.ollama.ok && status.model.installed && !!h?.ok && !!probe?.ok && status.resources.ok;
  const hint = !h ? "checking…" : ready
    ? `Ready · ${tools.length} MCP tools · Wikipedia only with approval${status.resources.warning ? " · low headroom" : ""}`
    : "Not ready: open for details";
  return (
    <div className="mt-2" data-testid="agent-status">
      {!status.resources.ok && <Note>{status.resources.detail}</Note>}
      <Disclosure title="AI Agent status" hint={hint}>
        <Row label="Model and Ollama" tone={status.ollama.ok && status.model.installed ? "ok" : "bad"}>
          {visible(status.model.label)} on local Ollama ({status.ollama.ok ? "connected" : "not reachable"}
          {status.model.installed ? "" : "; model not installed"}). No paid or hosted model is used.
        </Row>
        <Row label="LangChain / LangGraph harness" tone={!h ? undefined : h.ok && h.sandbox_exec ? "ok" : "bad"}>
          {!h ? "Checking…" : h.ok ? (
            <>Supervised agent: {visible(h.agent_sandbox ?? "")}. {visible(h.approval ?? "")}.
              {probe?.versions && <span className="block font-mono text-xs">{Object.entries(probe.versions)
                .map(([k, v]) => `${k} ${v ?? "?"}`).join(" · ")}</span>}</>
          ) : visible(h.error ?? "Unavailable.")}
        </Row>
        <Row label="MCP server and discovered tools" tone={!probe ? undefined : probe.mcp?.ok ? "ok" : "bad"}>
          {probe?.mcp ? <>{visible(probe.mcp.server ?? "SamToolkit")}: <span className="font-mono text-xs">
            {tools.length ? tools.map(visible).join(", ") : "none found"}</span>{probe.mcp.error && ` (${visible(probe.mcp.error)})`}.
            Read-only; each call needs your approval.</> : "Not checked yet."}
        </Row>
        <Row label="Wikipedia (separate harness capability)" tone={!wiki ? undefined : wiki.available ? "ok" : "bad"}>
          {wiki?.available ? <>Only after you approve a search card: {visible(wiki.provider)} at{" "}
            <span className="font-mono text-xs">{visible(wiki.hostname)}</span>, at most {wiki.max_results} results,
            no retries. {wiki.rate_limit?.readable
              ? `${wiki.rate_limit.searches_last_hour}/${wiki.rate_limit.max_per_hour} searches in the last hour; one per request.`
              : "Rate-limit state unreadable: searches will be refused."} Snippets are quoted, not fact-checked.</>
            : wiki ? "Unavailable." : "Not checked yet."}
        </Row>
        <Row label="Workspace" tone="ok">
          <span className="break-all font-mono text-xs">{visible(status.workspace)}</span> (fixed; read-only;
          the browser never chooses a path).
        </Row>
        <Row label="Resources" tone={!status.resources.ok ? "bad" : status.resources.warning ? "warn" : "ok"}>
          {visible(status.resources.detail)}
        </Row>
        <Row label="Not available">
          <ul className="m-0 list-disc pl-4">{status.unavailable.map((u) => <li key={u}>{visible(u)}</li>)}</ul>
          {probe?.samtoolkit_web_search && (
            <span className="block text-xs">SamToolkit web search lock closed:{" "}
              {probe.samtoolkit_web_search.code_lock_closed === true ? "yes" : "unknown"}.</span>
          )}
        </Row>
        <button type="button" onClick={onRefresh} disabled={refreshing}
          className="mt-1 h-7 rounded-md px-2 text-xs text-fg-muted hover:bg-muted-strong hover:text-fg disabled:opacity-50">
          {refreshing ? "Checking…" : "Check again"}
        </button>
      </Disclosure>
    </div>
  );
}
