import { TalkDialog } from "../../components/Dialog";

/** Asked when a link or browser Back would leave the page with casting not saved yet. */
export function LeaveCastingDialog({
  saving,
  onSave,
  onDiscard,
  onStay,
}: {
  saving: boolean;
  onSave: () => void;
  onDiscard: () => void;
  onStay: () => void;
}) {
  return (
    <TalkDialog
      title="Save your casting?"
      onClose={onStay}
      dismissable={!saving} // once the save is on its way, it decides
      footer={
        <>
          <button className="key quiet" disabled={saving} onClick={onStay}>
            stay here
          </button>
          <button className="key danger" disabled={saving} onClick={onDiscard}>
            leave without saving
          </button>
          <button className="key" disabled={saving} onClick={onSave}>
            {saving ? "saving…" : "save and leave"}
          </button>
        </>
      }
    >
      <p className="text-[12.5px]">You changed the cast for this book and haven't saved it yet.</p>
    </TalkDialog>
  );
}
