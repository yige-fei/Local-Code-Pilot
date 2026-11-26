import { memo, useEffect, useState } from "react";
import type { ExplainHandler, Message, ModelInfo, Report } from "../types";
import { functionInfo } from "../lib/functions";
import { CodeFrame, CopyButton } from "./CodeBlock";
import { Disclosure, Note, SourcesAndDiagnostics, StatusLine } from "./Diagnostics";
import { AgentAnswer } from "./AgentAnswer";
import { AlertIcon, RetryIcon } from "./Icons";
import { Markdown } from "./Markdown";
import { ShownExcerpts } from "./ExplainCode";
import { OtherLocations } from "./OtherLocations";

/** Display name, matching server/api.py model_label() when the model list is unavailable. */
export function modelName(name: string | null | undefined, models: ModelInfo[]): string {
  if (!name) return "";
  const known = models.find((m) => m.name === name)?.label;
  return known ?? (name.split(":")[0].split("/").pop() ?? name).replace(/[-_.]?gguf$/i, "");
}

function seconds(ms: number | null) {
  if (ms == null) return "";
  return ms < 1000 ? "<1 s" : `${(ms / 1000).toFixed(ms < 10000 ? 1 : 0)} s`;
}

function SectionLabel({ children }: { children: string }) {
  return <p className="mb-1 mt-4 text-xs font-semibold uppercase tracking-wide text-fg-subtle first:mt-0">{children}</p>;
}

function DebugAnswer({ report, content }: { report: Report; content: string }) {
  const exception = report.exception ? `${report.exception.type}${report.exception.message ? `: ${report.exception.message}` : ""}` : "";
  const hasSections = report.causes || report.fix || report.unresolved?.length;
  return (
    <>
      {exception && (
        <p className="mb-3 break-words font-mono text-[13px] text-fg-muted">
          <span className="text-danger">●</span> {exception}
        </p>
      )}
      {hasSections ? (
        <>
          {report.causes && <><SectionLabel>Root cause</SectionLabel><Markdown text={report.causes} /></>}
          {!!report.unresolved?.length && (
            <><SectionLabel>Unresolved</SectionLabel><Markdown text={report.unresolved.map((u) => `- ${u}`).join("\n")} /></>
          )}
          {report.fix && <><SectionLabel>Suggested fix · not applied or tested</SectionLabel><Markdown text={report.fix} /></>}
        </>
      ) : content ? <Markdown text={content} /> : null}
      {report.notes?.map((n, i) => <Note key={i}>{n}</Note>)}
      {report.facts_text && (
        <Disclosure title="Established facts" hint="parsed by Python from the traceback; independent of the model">
          <CodeFrame language="facts" text={report.facts_text} maxHeight={420} />
        </Disclosure>
      )}
    </>
  );
}

function InvestigationAnswer({ report, content }: { report: Report; content: string }) {
  return (
    <>
      {report.trace_text && (
        <>
          <SectionLabel>Static call trace · from source, not a runtime trace</SectionLabel>
          <CodeFrame language="trace" text={report.trace_text} maxHeight={360} />
        </>
      )}
      {content && <><SectionLabel>Interpretation · not fact-checked</SectionLabel><Markdown text={content} /></>}
      {report.prose_notes?.map((n, i) => <Note key={i}>{n}</Note>)}
    </>
  );
}

/** Qwen's explanation of code the user selected: labelled with that source, apart from source-first results. */
function ExplainedAnswer({ report, content, model }: { report: Report; content: string; model: string }) {
  const s = report.selection;
  return (
    <>
      <SectionLabel>{`Explanation by ${model || "the local model"} · selected code only · not fact-checked`}</SectionLabel>
      {s && (
        <p className="mb-3 text-xs text-fg-subtle" data-testid="explained-source">
          <span className="break-all font-mono text-fg-muted">
            {s.name ? `${s.name} · ` : ""}{s.path} · {s.start_line === s.end_line ? `line ${s.start_line}` : `lines ${s.start_line}–${s.end_line}`}
          </span>
          <span>
            {s.complete ? " · whole definition given" : s.not_shown ? ` · not given: ${s.not_shown}` : " · only these lines given"}
          </span>
        </p>
      )}
      {content && <Markdown text={content} />}
    </>
  );
}

function AssistantBody({ message, conversationId, models, onExplain, busy }: {
  message: Message; conversationId?: string; models: ModelInfo[]; onExplain?: ExplainHandler; busy?: boolean;
}) {
  const report = message.report;
  if (message.function === "agent") return <AgentAnswer message={message} />;  // plain text, never Markdown
  if (message.error && !report?.facts_text) {
    return (
      <p className="flex gap-2 text-danger" role="alert">
        <AlertIcon size={16} className="mt-1 shrink-0" />
        <span>{message.content || report?.summary || "Something went wrong."}</span>
      </p>
    );
  }
  if (!report) return <Markdown text={message.content} />;
  return (
    <>
      {report.debug ? <DebugAnswer report={report} content={message.content} />
        : report.investigation ? <InvestigationAnswer report={report} content={message.content} />
          : report.explain_selected ? <ExplainedAnswer report={report} content={message.content} model={modelName(message.model, models)} />
            : message.content ? <Markdown text={message.content} /> : null}
      {report.search_mode === "source_first" && onExplain && !!report.context?.length && (
        <ShownExcerpts messageId={message.id} excerpts={report.context} onExplain={onExplain} busy={busy} />
      )}
      {!report.debug && !report.investigation && conversationId && !!report.others?.length && (
        <OtherLocations conversationId={conversationId} messageId={message.id} locations={report.others}
          onExplain={onExplain} busy={busy} />
      )}
      {!report.debug && !report.investigation && report.notes?.map((n, i) => <Note key={i}>{n}</Note>)}
      {report.summary && <StatusLine level={report.level}>{report.summary}</StatusLine>}
      <SourcesAndDiagnostics report={report} />
    </>
  );
}

export const MessageItem = memo(function MessageItem({ message, models, onRetry, conversationId, onExplain, busy }: {
  message: Message; models: ModelInfo[]; onRetry?: () => void; conversationId?: string;
  onExplain?: ExplainHandler; busy?: boolean;
}) {
  if (message.role === "user") {
    const code = message.report?.traceback;
    return (
      <div className="flex justify-end">
        <div className={`max-w-[85%] rounded-2xl bg-muted px-4 py-2.5 ${code ? "w-full sm:w-auto" : ""}`}>
          {code ? (
            <pre className="code-body m-0 max-h-80 overflow-auto whitespace-pre text-[12.5px]">{message.content}</pre>
          ) : (
            <p className="m-0 whitespace-pre-wrap break-words">{message.content}</p>
          )}
        </div>
      </div>
    );
  }
  const fn = functionInfo(message.function);
  const meta = [fn.label, modelName(message.model, models), seconds(message.elapsed_ms)].filter(Boolean).join(" · ");
  return (
    <div className="group/msg">
      <AssistantBody message={message} conversationId={conversationId} models={models} onExplain={onExplain} busy={busy} />
      <div className="mt-2 flex h-7 items-center gap-1 text-xs text-fg-subtle">
        <span className="truncate pr-1">{meta}</span>
        {message.content && !message.error && (
          <CopyButton text={message.content} className="opacity-100 sm:opacity-0 sm:group-hover/msg:opacity-100 sm:focus-visible:opacity-100" />
        )}
        {onRetry && (
          <button type="button" onClick={onRetry}
            className="inline-flex h-7 items-center gap-1.5 rounded-md px-2 text-xs text-fg-muted hover:bg-muted-strong hover:text-fg">
            <RetryIcon size={14} /> Retry
          </button>
        )}
      </div>
    </div>
  );
});

export function Thinking({ label, startedAt }: { label: string; startedAt: number }) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, []);
  const elapsed = Math.max(0, Math.floor((now - startedAt) / 1000));
  return (
    <div className="flex items-center gap-3 text-fg-muted" role="status" aria-live="polite">
      <span className="flex gap-1" aria-hidden="true">
        <span className="thinking-dot h-1.5 w-1.5 rounded-full bg-fg-muted" />
        <span className="thinking-dot h-1.5 w-1.5 rounded-full bg-fg-muted" />
        <span className="thinking-dot h-1.5 w-1.5 rounded-full bg-fg-muted" />
      </span>
      <span className="text-sm">{label}{elapsed >= 2 ? ` · ${elapsed}s` : ""}</span>
    </div>
  );
}
