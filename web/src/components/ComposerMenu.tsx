import * as Menu from "@radix-ui/react-dropdown-menu";
import type { FunctionId, Status } from "../types";
import { FUNCTIONS } from "../lib/functions";
import { AgentIcon, BranchIcon, BugIcon, ChatIcon, CheckIcon, PlusIcon, SearchIcon } from "./Icons";

export const FUNCTION_ICONS = { general: ChatIcon, search: SearchIcon, investigate: BranchIcon, debug: BugIcon, agent: AgentIcon };

const itemClass =
  "group relative flex cursor-default select-none items-start gap-3 rounded-lg py-2 pl-3 pr-8 text-sm outline-none " +
  "data-[highlighted]:bg-muted data-[disabled]:cursor-not-allowed data-[disabled]:opacity-50";
const labelClass = "px-3 pb-1 pt-2 text-xs font-semibold uppercase tracking-wide text-fg-subtle";

export function ComposerMenu({ fn, model, status, onFunction, onModel, disabled }: {
  fn: FunctionId; model: string; status: Status | null;
  onFunction: (fn: FunctionId) => void; onModel: (model: string) => void; disabled?: boolean;
}) {
  const models = status?.models ?? [];
  const general = fn === "general";
  return (
    <Menu.Root modal={false}>
      <Menu.Trigger asChild disabled={disabled}>
        <button type="button" aria-label="Choose function and model"
          className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-line text-fg-muted hover:bg-muted hover:text-fg disabled:opacity-50 data-[state=open]:bg-muted data-[state=open]:text-fg">
          <PlusIcon size={18} />
        </button>
      </Menu.Trigger>
      <Menu.Portal>
        <Menu.Content side="top" align="start" sideOffset={10} collisionPadding={12}
          className="z-50 max-h-[min(70vh,var(--radix-dropdown-menu-content-available-height))] w-[min(340px,calc(100vw-24px))] overflow-y-auto rounded-xl border border-line bg-surface p-1.5 text-fg shadow-pop">
          <Menu.Label className={labelClass}>Function</Menu.Label>
          <Menu.RadioGroup value={fn} onValueChange={(v) => onFunction(v as FunctionId)}>
            {FUNCTIONS.map((f) => {
              const Icon = FUNCTION_ICONS[f.id];
              return (
                <Menu.RadioItem key={f.id} value={f.id} className={itemClass}>
                  <Icon size={17} className="mt-0.5 shrink-0 text-fg-muted" />
                  <span className="min-w-0">
                    <span className="block font-medium leading-5">{f.label}</span>
                    <span className="block text-xs leading-4 text-fg-muted">{f.description}</span>
                  </span>
                  <Menu.ItemIndicator className="absolute right-2.5 top-2.5 text-accent"><CheckIcon size={16} /></Menu.ItemIndicator>
                </Menu.RadioItem>
              );
            })}
          </Menu.RadioGroup>
          <Menu.Separator className="mx-1.5 my-1.5 h-px bg-line" />
          <Menu.Label className={labelClass}>Model</Menu.Label>
          {general ? (
            models.length ? (
              <Menu.RadioGroup value={model} onValueChange={onModel}>
                {models.map((m) => (
                  <Menu.RadioItem key={m.name} value={m.name} disabled={!m.supported} className={itemClass}>
                    <span className="min-w-0">
                      <span className="block truncate font-medium leading-5">{m.label}</span>
                      <span className="block truncate text-xs leading-4 text-fg-muted">
                        {[m.parameter_size, m.quantization, m.supported ? null : "cannot chat"].filter(Boolean).join(" · ") || m.name}
                      </span>
                    </span>
                    <Menu.ItemIndicator className="absolute right-2.5 top-2.5 text-accent"><CheckIcon size={16} /></Menu.ItemIndicator>
                  </Menu.RadioItem>
                ))}
              </Menu.RadioGroup>
            ) : (
              <p className="px-3 py-2 text-xs text-fg-muted">
                {status?.ollama.ok === false ? status.ollama.detail : "No local models found."}
              </p>
            )
          ) : (
            <div className="px-3 pb-2 pt-1">
              <p className="flex items-center justify-between gap-2 text-sm font-medium">
                {status?.coding_model_label ?? "Validated coding model"}
                <CheckIcon size={16} className="text-accent" />
              </p>
              <p className="mt-0.5 text-xs leading-4 text-fg-muted">
                {fn === "agent"
                  ? "The AI Agent always uses this model; its prompts, validator and approvals were tested with it."
                  : "Coding functions always use this model; their prompts and checks were validated with it."}
                {" "}Model choice applies to General chat.
              </p>
            </div>
          )}
        </Menu.Content>
      </Menu.Portal>
    </Menu.Root>
  );
}
