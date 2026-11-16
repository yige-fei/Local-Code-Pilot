import { useState, type ReactNode } from "react";
import type { ExplainHandler, Report } from "../types";
import { Note } from "./Diagnostics";

/** "Explain this code": asks the server to re-read one stored selection and, only if it still
 *  matches the search result, have Qwen explain exactly those lines. Refusals show inline. */
export function ExplainButton({ onExplain, disabled, name, where, children }: {
  onExplain: () => Promise<void>; disabled?: boolean; name?: string | null; where: string; children?: ReactNode;
}) {
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const run = async () => {
    setError(null);
    setRunning(true);
    try { await onExplain(); }
    catch (e) { setError(e instanceof Error ? e.message : "This code could not be explained."); }
    finally { setRunning(false); }
  };
  return (
    <>
      <div className="flex flex-wrap items-center gap-x-2">
        <button type="button" onClick={run} disabled={disabled || running}
          aria-label={`Explain this code: ${name ? `${name} at ` : ""}${where}`}
          className="inline-flex h-7 items-center rounded-md px-2 text-xs text-fg-muted hover:bg-muted-strong hover:text-fg disabled:opacity-50 disabled:hover:bg-transparent">
          {running ? "Explaining…" : "Explain this code"}
        </button>
        {children}
      </div>
      {error && <Note>{error}</Note>}
    </>
  );
}

type Excerpt = NonNullable<Report["context"]>[number];

const span = (c: Excerpt) => (c.start_line === c.end_line ? `${c.path}:${c.start_line}` : `${c.path}:${c.start_line}–${c.end_line}`);

/** The excerpts a source-first answer showed above, each with "Explain this code". Only excerpts
 *  stored with their identity (answers from this version on) are offered. */
export function ShownExcerpts({ messageId, excerpts, onExplain, busy }: {
  messageId: number; excerpts: Excerpt[]; onExplain: ExplainHandler; busy?: boolean;
}) {
  const offered = excerpts.map((c, i) => ({ c, n: i + 1 })).filter(({ c }) => c.kind === "retrieved_source" && c.basis);
  if (!offered.length) return null;
  return (
    <div className="mt-4" data-testid="shown-excerpts">
      <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-fg-subtle">Code shown above · explain</p>
      <ul className="space-y-1">
        {offered.map(({ c, n }) => (
          <li key={n}>
            <ExplainButton disabled={busy} name={c.name} where={span(c)}
              onExplain={() => onExplain(messageId, "excerpts", n, `Explain this code: ${c.name ? `${c.name} · ` : ""}${span(c)}`)}>
              <span className="min-w-0 break-all font-mono text-xs">
                {c.name && <span className="text-fg">{c.name} </span>}
                <span className="text-fg-subtle">{span(c)}</span>
              </span>
            </ExplainButton>
          </li>
        ))}
      </ul>
    </div>
  );
}
