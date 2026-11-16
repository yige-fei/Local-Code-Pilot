import { useEffect, useLayoutEffect, useRef, type FormEvent, type KeyboardEvent } from "react";
import type { FunctionId, Status } from "../types";
import { functionInfo } from "../lib/functions";
import { ComposerMenu, FUNCTION_ICONS } from "./ComposerMenu";
import { ArrowUpIcon } from "./Icons";

const MAX_HEIGHT = 280;

export function Composer({ value, onChange, onSubmit, busy, fn, model, modelLabel, status, onFunction, onModel,
  autoFocus, hint }: {
  value: string; onChange: (v: string) => void; onSubmit: () => void; busy: boolean;
  fn: FunctionId; model: string; modelLabel: string; status: Status | null;
  onFunction: (fn: FunctionId) => void; onModel: (m: string) => void; autoFocus?: boolean; hint?: string | null;
}) {
  const area = useRef<HTMLTextAreaElement>(null);
  const info = functionInfo(fn);
  const limit = status?.limits?.[fn];
  const over = limit != null && value.length > limit;
  const canSend = !busy && value.trim().length > 0 && !over;
  const Icon = FUNCTION_ICONS[fn];

  useLayoutEffect(() => {  // grow with the text, up to a limit
    const el = area.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, MAX_HEIGHT)}px`;
    el.style.overflowY = el.scrollHeight > MAX_HEIGHT ? "auto" : "hidden";
  }, [value]);

  useEffect(() => {
    if (autoFocus && window.matchMedia("(pointer: fine)").matches) area.current?.focus();
  }, [autoFocus, fn]);

  const submit = (event?: FormEvent) => {
    event?.preventDefault();
    if (canSend) onSubmit();
  };
  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      submit();
    }
  };

  return (
    <form onSubmit={submit} className="w-full">
      <div className="rounded-3xl border border-line-strong bg-surface px-3 pb-2.5 pt-3 transition-colors focus-within:border-fg-subtle">
        <label htmlFor="composer-input" className="sr-only">{info.placeholder}</label>
        <textarea id="composer-input" ref={area} rows={1} value={value}
          onChange={(e) => onChange(e.target.value)} onKeyDown={onKeyDown}
          placeholder={info.placeholder} spellCheck={fn === "general"}
          className={`block max-h-[280px] w-full resize-none bg-transparent px-1.5 text-[15px] leading-6 text-fg outline-none placeholder:text-fg-subtle ${fn === "debug" ? "font-mono text-[13px]" : ""}`}
          aria-describedby="composer-meta" />
        <div className="mt-2 flex items-center gap-2">
          <ComposerMenu fn={fn} model={model} status={status} onFunction={onFunction} onModel={onModel} />
          <p id="composer-meta" className="flex min-w-0 flex-1 items-center gap-1.5 text-xs text-fg-muted">
            <Icon size={14} className="shrink-0" />
            <span className="truncate">{info.label}<span className="text-fg-subtle"> · {modelLabel}</span></span>
          </p>
          {limit != null && value.length > limit * 0.8 && (
            <span className={`text-xs tabular-nums ${over ? "text-danger" : "text-fg-subtle"}`} aria-live="polite">
              {value.length.toLocaleString()}/{limit.toLocaleString()}
            </span>
          )}
          <button type="submit" disabled={!canSend} aria-label={busy ? "Waiting for answer" : "Send message"}
            className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-fg text-bg transition-opacity hover:opacity-85 disabled:cursor-not-allowed ${busy ? "" : "disabled:opacity-30"}`}>
            {busy ? <span className="h-4 w-4 animate-spin rounded-full border-2 border-bg/40 border-t-bg" aria-hidden="true" />
              : <ArrowUpIcon size={18} />}
          </button>
        </div>
      </div>
      {hint && <p className="mt-2 px-3 text-xs text-fg-muted" role="note">{hint}</p>}
    </form>
  );
}
