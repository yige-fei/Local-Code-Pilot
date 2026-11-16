import * as Dialog from "@radix-ui/react-alert-dialog";

export function ConfirmDelete({ title, open, onOpenChange, onConfirm }: {
  title: string; open: boolean; onOpenChange: (open: boolean) => void; onConfirm: () => void;
}) {
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-[var(--overlay)]" />
        <Dialog.Content className="fixed left-1/2 top-1/2 z-50 w-[min(400px,calc(100vw-32px))] -translate-x-1/2 -translate-y-1/2 rounded-2xl border border-line bg-surface p-6 text-fg shadow-pop">
          <Dialog.Title className="text-base font-semibold">Delete chat?</Dialog.Title>
          <Dialog.Description className="mt-2 text-sm leading-6 text-fg-muted">
            “<span className="break-words text-fg">{title}</span>” and all of its messages will be permanently
            deleted from this computer.
          </Dialog.Description>
          <div className="mt-6 flex justify-end gap-2">
            <Dialog.Cancel asChild>
              <button type="button" className="h-9 rounded-lg border border-line px-4 text-sm font-medium hover:bg-muted">Cancel</button>
            </Dialog.Cancel>
            <Dialog.Action asChild>
              <button type="button" onClick={onConfirm}
                className="h-9 rounded-lg bg-danger px-4 text-sm font-medium text-white hover:opacity-90 dark:text-[#1a0d0b]">
                Delete
              </button>
            </Dialog.Action>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
