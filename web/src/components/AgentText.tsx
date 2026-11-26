/** Rendering helpers for AI Agent content. Everything the agent, the model, a file or Wikipedia produced is
 *  untrusted: it is shown as plain text (never Markdown or HTML), with control and bidirectional-override
 *  characters made visible so they cannot reorder or hide what an approval card says. */

const INVISIBLE = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f-\u009f​-‏‪-‮⁠-⁤⁦-⁩﻿]/g;

export function visible(text: unknown): string {
  return String(text ?? "").replace(INVISIBLE, (c) => `⟨U+${c.charCodeAt(0).toString(16).toUpperCase().padStart(4, "0")}⟩`);
}

export function PlainText({ text, className = "" }: { text: unknown; className?: string }) {
  return <p className={`m-0 whitespace-pre-wrap break-words ${className}`}>{visible(text)}</p>;
}

/** Only a plain https://en.wikipedia.org/wiki/… address becomes a link; anything else stays text. */
export function wikipediaUrl(url: unknown): string | null {
  if (typeof url !== "string" || !/^https:\/\/en\.wikipedia\.org\/wiki\/[^\s"'<>\\`]+$/.test(url)) return null;
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" && parsed.hostname === "en.wikipedia.org" && !parsed.username
      && !parsed.password && !parsed.port ? parsed.href : null;
  } catch {
    return null;
  }
}

export function SourceLink({ url }: { url: string }) {
  const safe = wikipediaUrl(url);
  return safe
    ? <a href={safe} target="_blank" rel="noopener noreferrer nofollow" className="break-all font-mono text-xs">{visible(safe)}</a>
    : <span className="break-all font-mono text-xs text-fg-muted">{visible(url)} (not a Wikipedia article link; not linked)</span>;
}

export function Badge({ kind }: { kind: "verified" | "reported" | "bridge" }) {
  const text = { verified: "Supervisor-verified", reported: "Agent-reported", bridge: "This server" }[kind];
  const tone = kind === "verified" ? "border-success text-success" : kind === "reported" ? "border-line-strong text-fg-muted"
    : "border-line text-fg-subtle";
  return <span className={`ml-2 inline-block rounded border px-1.5 align-middle text-[10px] font-medium uppercase tracking-wide ${tone}`}>{text}</span>;
}

export const json = (value: unknown) => visible(JSON.stringify(value, null, 2) ?? "null");
