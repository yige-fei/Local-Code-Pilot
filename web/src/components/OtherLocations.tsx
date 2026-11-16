import { useState } from "react";
import { api } from "../api";
import type { ExplainHandler, LocationSource, OtherLocation } from "../types";
import { CodeFrame } from "./CodeBlock";
import { Note } from "./Diagnostics";
import { ExplainButton } from "./ExplainCode";
import { ChevronRightIcon } from "./Icons";

const LANGUAGES: Record<string, string> = {
  py: "python", pyi: "python", ts: "typescript", tsx: "typescript", js: "javascript", jsx: "javascript",
  mjs: "javascript", cjs: "javascript",
};
const language = (path = "") => LANGUAGES[path.split(".").pop()?.toLowerCase() ?? ""] ?? "text";

/** Source rows with right-aligned line numbers, as in the answer's own excerpts. */
export function numbered(rows: { line: number; text: string }[]) {
  const width = String(rows[rows.length - 1].line).length;
  return rows.map((r) => `${String(r.line).padStart(width)} | ${r.text}`).join("\n");
}

function caveat(o: OtherLocation) {
  if (o.mention) return "mention";
  if (o.unsupported_terms?.length) return "not confirmed";
  if (o.test) return "test code";
  return null;
}

type View = { loading: boolean; result?: LocationSource; error?: string };

/** "View code" for the answer's "Other candidates": the server re-reads one stored location
 *  (ids only, at most 20 lines) and refuses it if the code has changed since the search. */
export function OtherLocations({ conversationId, messageId, locations, onExplain, busy }: {
  conversationId: string; messageId: number; locations: OtherLocation[]; onExplain?: ExplainHandler; busy?: boolean;
}) {
  const [views, setViews] = useState<Record<number, View>>({});
  const toggle = async (n: number) => {
    if (views[n]) {
      setViews(({ [n]: _, ...rest }) => rest);
      return;
    }
    setViews((v) => ({ ...v, [n]: { loading: true } }));
    try {
      const result = await api.location(conversationId, messageId, n);
      setViews((v) => (v[n] ? { ...v, [n]: { loading: false, result } } : v));
    } catch (e) {
      const error = e instanceof Error ? e.message : "This location could not be loaded.";
      setViews((v) => (v[n] ? { ...v, [n]: { loading: false, error } } : v));
    }
  };
  return (
    <div className="mt-4" data-testid="other-locations">
      <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-fg-subtle">Other candidates · view code</p>
      <ul className="space-y-1">
        {locations.map((o) => {
          const view = views[o.n];
          const result = view?.result;
          const where = `${o.path}:${o.line}`;
          return (
            <li key={o.n}>
              <div className="flex flex-wrap items-center gap-x-2">
                <button type="button" onClick={() => toggle(o.n)} aria-expanded={!!view}
                  aria-label={`${view ? "Hide" : "View"} code: ${o.name ? `${o.name} at ` : ""}${where}`}
                  className="inline-flex h-7 items-center gap-1.5 rounded-md px-2 text-xs text-fg-muted hover:bg-muted-strong hover:text-fg">
                  <ChevronRightIcon size={14} className={`shrink-0 transition-transform ${view ? "rotate-90" : ""}`} />
                  {view ? "Hide code" : "View code"}
                </button>
                <span className="min-w-0 break-all font-mono text-xs">
                  {o.name && <span className="text-fg">{o.name} </span>}
                  <span className="text-fg-subtle">{where}</span>
                </span>
                {caveat(o) && <span className="text-xs text-fg-subtle">· {caveat(o)}</span>}
              </div>
              {view?.loading && <p className="ml-2 text-xs text-fg-subtle" role="status">Reading the current source…</p>}
              {view?.error && <Note>{view.error}</Note>}
              {result && result.status !== "SOURCE_SHOWN" && <Note>{result.detail ?? "This location cannot be shown."}</Note>}
              {result?.status === "SOURCE_SHOWN" && !!result.rows?.length && (
                <div className="mb-2">
                  <p className="mt-1 text-xs text-fg-subtle" data-testid="view-code-label">
                    <span className="break-all font-mono text-fg-muted">
                      {result.path} · {result.start_line === result.end_line
                        ? `line ${result.start_line}` : `lines ${result.start_line}–${result.end_line}`}
                    </span>
                    {" · current source; not confirmed to do what you asked"}
                  </p>
                  <CodeFrame language={language(result.path)} text={numbered(result.rows)} maxHeight={420} />
                  {result.not_shown && (
                    <p className="-mt-2 text-xs text-fg-subtle">
                      {result.not_shown.charAt(0).toUpperCase() + result.not_shown.slice(1)}.
                    </p>
                  )}
                  {onExplain && (
                    <div className="mt-1">
                      <ExplainButton disabled={busy} name={o.name} where={where}
                        onExplain={() => onExplain(messageId, "locations", o.n,
                          `Explain this code: ${o.name ? `${o.name} · ` : ""}${where}`)} />
                    </div>
                  )}
                </div>
              )}
            </li>
          );
        })}
      </ul>
    </div>
  );
}
