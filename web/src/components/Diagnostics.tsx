import type { ReactNode } from "react";
import type { Citation, Level, Report } from "../types";
import { CodeFrame } from "./CodeBlock";
import { AlertIcon, CheckIcon, ChevronRightIcon, InfoIcon } from "./Icons";

const LEVEL_STYLE: Record<string, string> = {
  success: "text-fg-muted",
  info: "text-fg-muted",
  warning: "text-warning",
  error: "text-danger",
};

/** One quiet line explaining what the backend status means. */
export function StatusLine({ level, children }: { level: Level | undefined; children: ReactNode }) {
  const tone = LEVEL_STYLE[level ?? "info"] ?? LEVEL_STYLE.info;
  const Icon = level === "warning" || level === "error" ? AlertIcon : level === "success" ? CheckIcon : InfoIcon;
  return (
    <p className={`mt-3 flex gap-2 text-[13px] leading-5 ${tone}`} role={level === "error" ? "alert" : undefined}>
      <Icon size={15} className="mt-0.5 shrink-0" />
      <span>{children}</span>
    </p>
  );
}

export function Note({ children }: { children: ReactNode }) {
  return (
    <p className="mt-2 flex gap-2 rounded-lg bg-warning-bg px-3 py-2 text-[13px] leading-5 text-warning">
      <AlertIcon size={15} className="mt-0.5 shrink-0" />
      <span>{children}</span>
    </p>
  );
}

/** A native disclosure: keyboard accessible, closed by default. */
export function Disclosure({ title, hint, children, defaultOpen = false }: {
  title: string; hint?: string; children: ReactNode; defaultOpen?: boolean;
}) {
  return (
    <details className="group/disc mt-3 rounded-xl border border-line" open={defaultOpen}>
      <summary className="flex cursor-pointer list-none items-center gap-2 rounded-xl px-3 py-2 text-[13px] text-fg-muted hover:bg-muted [&::-webkit-details-marker]:hidden">
        <ChevronRightIcon size={14} className="shrink-0 transition-transform group-open/disc:rotate-90" />
        <span className="font-medium text-fg">{title}</span>
        {hint && <span className="truncate text-fg-subtle">{hint}</span>}
      </summary>
      <div className="border-t border-line px-3 pb-3 pt-1 text-[13px] leading-5">{children}</div>
    </details>
  );
}

function Heading({ children }: { children: ReactNode }) {
  return <h4 className="mb-1 mt-3 break-words text-xs font-semibold text-fg-muted">{children}</h4>;
}

function Citations({ citations }: { citations: Citation[] | null | undefined }) {
  if (citations == null) return null;
  return (
    <>
      <Heading>Citation location checks</Heading>
      <p className="text-fg-subtle">A located citation means the line was in the evidence shown to the model.
        It does not verify the explanation.</p>
      {citations.length === 0 ? <p className="mt-1 text-fg-muted">No source citations in the answer.</p> : (
        <ul className="mt-1 space-y-1">
          {citations.map((c, i) => (
            <li key={i} className="flex flex-wrap items-baseline gap-x-2 font-mono text-xs">
              <span className={c.status?.startsWith("LOCATED") || c.status?.startsWith("CONTEXT_LOCATED")
                ? "text-success" : c.status === "FILE_IN_EVIDENCE" || c.status === "TRACEBACK_CLAIM_NOT_RETRIEVED"
                  ? "text-fg-muted" : "text-warning"}>{c.status}</span>
              <span className="break-all text-fg">{c.citation}</span>
            </li>
          ))}
        </ul>
      )}
    </>
  );
}

const lang = (path = "") => {
  const ext = path.split(".").pop()?.toLowerCase() ?? "";
  return ({ py: "python", ts: "typescript", tsx: "typescript", js: "javascript", md: "markdown", json: "json" } as Record<string, string>)[ext] ?? "text";
};

function SearchEvidence({ report }: { report: Report }) {
  return (
    <>
      {report.query && <><Heading>Search query proposed by the model</Heading><code className="font-mono text-xs">{report.query}</code></>}
      {report.search_mode === "keyword_fallback" && (
        <Note>Exact search found nothing. These are keyword candidates, not confirmed answers
          {report.terms?.length ? ` (terms: ${report.terms.join(", ")})` : ""}.</Note>
      )}
      {!!report.matches?.length && (
        <>
          <Heading>Search matches ({report.matches.length}{report.truncated ? ", more not shown" : ""})</Heading>
          <CodeFrame language="matches" maxHeight={240}
            text={report.matches.map((m) => `${m.path}:${m.line}  ${m.text ?? ""}`).join("\n")} />
        </>
      )}
      {report.context?.map((c, i) => (
        <div key={i}>
          <Heading>{c.kind === "selected_source" ? "Selected source given to the model" : "Surrounding context (not proof)"}: {c.path} lines {c.start_line}–{c.end_line}</Heading>
          <CodeFrame language={lang(c.path)} text={String(c.text ?? "")} maxHeight={320} />
        </div>
      ))}
    </>
  );
}

function InvestigationEvidence({ report }: { report: Report }) {
  return (
    <>
      {!!report.files?.length && <><Heading>Files inspected</Heading><p className="font-mono text-xs">{report.files.join(", ")}</p></>}
      {report.steps?.map((s) => (
        <div key={s.step}>
          <Heading>Step {s.step}: {s.action === "follow_call" ? "follow call to" : "search"} {s.query || "—"}</Heading>
          <p className="font-mono text-xs text-fg-muted">{[s.from && `from ${s.from}`, s.origin, s.status].filter(Boolean).join(" · ")}</p>
          {s.detail && <p className="mt-1 text-warning">{s.detail}</p>}
          {!!s.matches?.length && <CodeFrame language="matches" maxHeight={200}
            text={s.matches.map((m) => `${m.path}:${m.line}  ${m.text}`).join("\n")} />}
          {s.context && <CodeFrame language={lang(s.context.path)} maxHeight={260}
            text={`# ${s.context.path} lines ${s.context.start_line}–${s.context.end_line}\n${s.context.text}`} />}
        </div>
      ))}
    </>
  );
}

/** "Sources & diagnostics": evidence, citation checks, counts and status codes. */
export function SourcesAndDiagnostics({ report }: { report: Report }) {
  const isSearch = !report.debug && !report.investigation;
  const sources = isSearch ? (report.matches?.length ?? 0) + (report.context?.length ?? 0) : report.files?.length;
  const hint = [sources ? `${sources} source${sources === 1 ? "" : "s"}` : null,
    report.citations ? `${report.citations.length} citation${report.citations.length === 1 ? "" : "s"}` : null]
    .filter(Boolean).join(" · ");
  return (
    <Disclosure title="Sources & diagnostics" hint={hint}>
      {isSearch && <SearchEvidence report={report} />}
      {report.investigation && <InvestigationEvidence report={report} />}
      {report.debug && report.fix_check && <><Heading>Patch check</Heading><p>{report.fix_check}</p></>}
      <Citations citations={report.citations} />
      <Heading>Status</Heading>
      <p className="font-mono text-xs text-fg-muted">
        {report.status}
        {report.tool_calls != null && ` · ${report.tool_calls} read-only tool call${report.tool_calls === 1 ? "" : "s"}`}
        {report.model_calls != null && ` · ${report.model_calls} model call${report.model_calls === 1 ? "" : "s"}`}
        {report.search_calls != null && ` · ${report.search_calls} repository searches`}
        {report.reads != null && ` · ${report.reads} guarded read${report.reads === 1 ? "" : "s"}`}
      </p>
      {report.detail && <p className="mt-1 text-fg-muted">{report.detail}</p>}
      {report.truncated_report && <p className="mt-1 text-fg-subtle">Part of this report was too large to store.</p>}
    </Disclosure>
  );
}
