import * as Menu from "@radix-ui/react-dropdown-menu";
import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import type { Conversation } from "../types";
import { ComposeIcon, LogoMark, MoreIcon, PencilIcon, SidebarIcon, TrashIcon } from "./Icons";

const iconButton = "flex h-8 w-8 items-center justify-center rounded-lg text-fg-muted hover:bg-muted-strong hover:text-fg";

function ConversationRow({ conversation, active, pending, onSelect, onRename, onDelete }: {
  conversation: Conversation; active: boolean; pending: boolean;
  onSelect: () => void; onRename: (title: string) => void; onDelete: () => void;
}) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(conversation.title);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (editing) {
      setDraft(conversation.title);
      // After the menu closes and returns focus, move it into the field.
      window.setTimeout(() => { input.current?.focus(); input.current?.select(); }, 0);
    }
  }, [editing, conversation.title]);

  const finish = (save: boolean) => {
    setEditing(false);
    const title = draft.trim();
    if (save && title && title !== conversation.title) onRename(title);
  };
  const onKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter") { e.preventDefault(); finish(true); }
    if (e.key === "Escape") { e.preventDefault(); finish(false); }
  };

  if (editing) {
    return (
      <li className="px-2">
        <input ref={input} value={draft} maxLength={120} onChange={(e) => setDraft(e.target.value)}
          onKeyDown={onKeyDown} onBlur={() => finish(true)} aria-label="Chat title"
          className="h-9 w-full rounded-lg border border-accent bg-surface px-2.5 text-sm text-fg outline-none" />
      </li>
    );
  }
  return (
    <li className="group/row relative px-2">
      <button type="button" onClick={onSelect} aria-current={active ? "page" : undefined}
        className={`flex h-9 w-full items-center rounded-lg pl-2.5 pr-9 text-left text-sm ${
          active ? "bg-muted-strong text-fg" : "text-fg-muted hover:bg-muted hover:text-fg"}`}>
        <span className="truncate">{conversation.title}</span>
        {pending && <span className="ml-2 h-1.5 w-1.5 shrink-0 animate-pulse rounded-full bg-accent" aria-label="waiting for answer" />}
      </button>
      <Menu.Root modal={false}>
        <Menu.Trigger asChild>
          <button type="button" aria-label={`Options for ${conversation.title}`}
            className={`absolute right-3 top-1/2 flex h-7 w-7 -translate-y-1/2 items-center justify-center rounded-md text-fg-muted hover:bg-line hover:text-fg data-[state=open]:opacity-100 ${
              active ? "opacity-100" : "opacity-100 md:opacity-0 md:group-hover/row:opacity-100 md:focus-visible:opacity-100"}`}>
            <MoreIcon size={16} />
          </button>
        </Menu.Trigger>
        <Menu.Portal>
          <Menu.Content align="start" side="bottom" sideOffset={4} collisionPadding={8}
            className="z-50 min-w-40 rounded-xl border border-line bg-surface p-1 text-sm text-fg shadow-pop">
            <Menu.Item onSelect={() => setEditing(true)}
              className="flex h-9 cursor-default items-center gap-2.5 rounded-lg px-2.5 outline-none data-[highlighted]:bg-muted">
              <PencilIcon size={16} className="text-fg-muted" /> Rename
            </Menu.Item>
            <Menu.Item onSelect={onDelete}
              className="flex h-9 cursor-default items-center gap-2.5 rounded-lg px-2.5 text-danger outline-none data-[highlighted]:bg-danger-bg">
              <TrashIcon size={16} /> Delete
            </Menu.Item>
          </Menu.Content>
        </Menu.Portal>
      </Menu.Root>
    </li>
  );
}

export function Sidebar({ conversations, activeId, pendingIds, storage, loading, onNew, onSelect, onRename,
  onDelete, onClose }: {
  conversations: Conversation[]; activeId: string | null; pendingIds: Set<string>; storage?: string;
  loading: boolean;
  onNew: () => void; onSelect: (id: string) => void; onRename: (id: string, title: string) => void;
  onDelete: (c: Conversation) => void; onClose: () => void;
}) {
  return (
    <nav aria-label="Chats" className="flex h-full w-64 flex-col bg-sidebar">
      <div className="flex h-14 shrink-0 items-center justify-between pl-4 pr-2">
        <span className="flex items-center gap-2.5 font-semibold tracking-tight">
          <LogoMark size={24} /> LocalCodePilot
        </span>
        <button type="button" onClick={onClose} className={iconButton} aria-label="Close sidebar">
          <SidebarIcon size={18} />
        </button>
      </div>
      <div className="px-2 pb-2">
        <button type="button" onClick={onNew}
          className="flex h-9 w-full items-center gap-2.5 rounded-lg px-2.5 text-sm font-medium text-fg hover:bg-muted">
          <ComposeIcon size={17} /> New chat
        </button>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto pb-3">
        <h2 className="px-4 pb-1 pt-3 text-xs font-medium text-fg-subtle">Recent</h2>
        {loading ? (
          <p className="px-4 py-2 text-sm text-fg-subtle">Loading…</p>
        ) : conversations.length === 0 ? (
          <p className="px-4 py-2 text-sm text-fg-subtle">No chats yet.</p>
        ) : (
          <ul className="space-y-0.5">
            {conversations.map((c) => (
              <ConversationRow key={c.id} conversation={c} active={c.id === activeId} pending={pendingIds.has(c.id)}
                onSelect={() => onSelect(c.id)} onRename={(t) => onRename(c.id, t)} onDelete={() => onDelete(c)} />
            ))}
          </ul>
        )}
      </div>
      <p className="shrink-0 border-t border-line px-4 py-3 text-xs leading-5 text-fg-subtle" title={storage}>
        Chats are stored only on this computer.
      </p>
    </nav>
  );
}
