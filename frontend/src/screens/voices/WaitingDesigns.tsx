import type { DesignOut } from "../../api/types";

const MAX_NAMED = 3; // more than this and the window's own list shows them better

/** The one line above the voice list saying which described voices are not finished. */
export function WaitingDesigns({
  designs,
  onOpen,
  onOpenList,
}: {
  designs: DesignOut[];
  onOpen: (designId: string) => void;
  onOpenList: () => void;
}) {
  if (designs.length === 0) return null;
  const making = designs.filter((d) => d.live_job_id !== null).length;
  const stopped = designs.filter((d) => d.live_job_id === null && d.takes.length === 0).length;
  const waiting = designs.length - making - stopped;
  const says = [
    waiting > 0 && `${waiting} voice${waiting === 1 ? " is" : "s are"} waiting for you to pick a take`,
    making > 0 && `${making} voice${making === 1 ? " is" : "s are"} being made`,
    stopped > 0 && `${stopped} voice${stopped === 1 ? "" : "s"} stopped before any take was made`,
  ].filter(Boolean);
  return (
    <div className="caststrip flex-wrap text-xs" role="region" aria-label="unfinished voices">
      <span className="text-ink-2">{says.join(" · ")}</span>
      {designs.length <= MAX_NAMED ? (
        designs.map((d) => (
          <button key={d.design_id} className="link" title={d.description} onClick={() => onOpen(d.design_id)}>
            open {d.name}
          </button>
        ))
      ) : (
        <button className="link" onClick={onOpenList}>
          open the list
        </button>
      )}
    </div>
  );
}
