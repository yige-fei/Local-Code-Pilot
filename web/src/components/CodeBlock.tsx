import { useState, type ReactNode } from "react";
import { CheckIcon, CopyIcon } from "./Icons";

export async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand("copy");
    area.remove();
    return ok;
  }
}

export function CopyButton({ text, label = "Copy", className = "" }: { text: string; label?: string; className?: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button type="button"
      onClick={async () => {
        if (await copyText(text)) {
          setCopied(true);
          window.setTimeout(() => setCopied(false), 1500);
        }
      }}
      className={`inline-flex h-7 items-center gap-1.5 rounded-md px-2 text-xs text-fg-muted hover:bg-muted-strong hover:text-fg ${className}`}
      aria-label={copied ? "Copied" : `${label} to clipboard`}>
      {copied ? <CheckIcon size={14} /> : <CopyIcon size={14} />}
      <span>{copied ? "Copied" : label}</span>
    </button>
  );
}

/** A framed code block with a language label and a copy button. */
export function CodeFrame({ language, text, children, maxHeight }: {
  language?: string; text: string; children?: ReactNode; maxHeight?: number;
}) {
  return (
    <div className="group/code my-3 overflow-hidden rounded-xl border border-line bg-code">
      <div className="flex h-9 items-center justify-between border-b border-line pl-4 pr-1.5">
        <span className="font-mono text-xs text-fg-subtle">{language || "text"}</span>
        <CopyButton text={text} />
      </div>
      <pre className="code-body m-0 overflow-auto px-4 py-3" style={maxHeight ? { maxHeight } : undefined}>
        <code>{children ?? text}</code>
      </pre>
    </div>
  );
}
