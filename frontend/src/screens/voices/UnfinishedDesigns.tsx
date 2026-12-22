import { useRef, useState } from "react";
import { flushSync } from "react-dom";

import { useBooks, useDiscardDesign, useUnfinishedDesigns } from "../../api/hooks";
import type { DesignOut } from "../../api/types";
import { STEP_GUARD_MS } from "../../components/Dialog";
import { PlainError, PlainErrorLine } from "../../components/PlainError";
import { designState, isConflict, isGone, whoFor } from "./newVoice";

/** Voices described earlier that no take was picked for: open one again, or discard it. In a
    character's window only that character's; otherwise all, each saying who it is for. */
export function UnfinishedDesigns({
  only,
  onOpen,
  onDiscarded,
}: {
  only: { book_id: string; character_id: string } | null;
  onOpen: (designId: string) => void;
  /** one is gone for good (the window says so: this list may be gone with it) */
  onDiscarded: (design: DesignOut) => void;
}) {
  const list = useUnfinishedDesigns();
  const books = useBooks();
  const discard = useDiscardDesign();
  const [asking, setAsking] = useState<string | null>(null);
  const askedAt = useRef(0); // "yes" can appear right under a double click on "discard"
  const designs = (list.data?.designs ?? []).filter(
    (d) =>
      only === null ||
      (d.for_character?.book_id === only.book_id && d.for_character.character_id === only.character_id),
  );
  if (list.error && !list.data) {
    return <PlainErrorLine as="div" className="mb-2 text-xs" error={list.error} fallback="Couldn't load unfinished voices" />;
  }
  if (designs.length === 0) return null;

  const forWhom = (d: DesignOut) => {
    if (only !== null || !d.for_character) return null;
    const title = books.data?.books.find((b) => b.book_id === d.for_character?.book_id)?.title;
    return `for ${whoFor(d.for_character)}${title ? `, ${title}` : ""}`;
  };
  /** Stop asking about this row. The button just pressed goes away, so the focus moves to the
      first of these elements that can take it, unless the user has gone on to something else. */
  const answered = (row: string, ...ids: string[]) => {
    const at = document.activeElement;
    const stillHere = at === document.body || document.getElementById(`unfinished-${row}`)?.contains(at);
    flushSync(() => setAsking(null));
    if (!stillHere) return;
    ids
      .map((id) => document.getElementById(id))
      .find((el) => el !== null && !el.matches(":disabled"))
      ?.focus();
  };
  const discardForGood = (d: DesignOut, neighbour: DesignOut | undefined) =>
    discard.mutate(d.design_id, {
      onSettled: (_out, error) => {
        if (error && !isGone(error)) return answered(d.design_id, `discard-${d.design_id}`, `open-${d.design_id}`);
        onDiscarded(d);
        answered(d.design_id, `open-${neighbour?.design_id}`, "design-description");
      },
    });
  return (
    <div className="mb-3 border-b border-hairline pb-2">
      <div className="tag">Unfinished</div>
      <ul className="-mx-1 my-0 max-h-[180px] list-none overflow-y-auto px-1 py-0" aria-label="unfinished voices">
        {designs.map((d, i) => {
          const id = d.design_id;
          return (
            <li key={id} id={`unfinished-${id}`} className="py-1.5" aria-label={d.name}>
              <div className="flex items-center gap-2 text-xs">
                <span className="min-w-0 flex-1 truncate" title={d.description}>
                  <b>{d.name}</b> <span className="text-ink-3">{d.description}</span>
                </span>
                <span className="flex-none text-ink-2">{designState(d)}</span>
                {asking === id ? (
                  <span className="flex-none">
                    discard for good?{" "}
                    {/* aria-disabled, not disabled: that would drop the focus out of the window */}
                    <button
                      className="link"
                      autoFocus
                      aria-disabled={discard.isPending}
                      onClick={() => {
                        if (discard.isPending || performance.now() - askedAt.current < STEP_GUARD_MS) return;
                        discardForGood(d, designs[i + 1] ?? designs[i - 1]);
                      }}
                    >
                      yes
                    </button>{" "}
                    /{" "}
                    <button
                      className="link"
                      aria-disabled={discard.isPending}
                      onClick={() => {
                        if (!discard.isPending) answered(id, `discard-${id}`);
                      }}
                    >
                      no
                    </button>
                  </span>
                ) : (
                  <span className="flex-none">
                    <button id={`open-${id}`} className="link" onClick={() => onOpen(id)}>
                      open
                    </button>{" "}
                    ·{" "}
                    <button
                      id={`discard-${id}`}
                      className="link"
                      disabled={d.live_job_id !== null}
                      title={d.live_job_id !== null ? "it can be discarded once it stops being made" : undefined}
                      onClick={() => {
                        discard.reset();
                        askedAt.current = performance.now();
                        setAsking(id);
                      }}
                    >
                      discard
                    </button>
                  </span>
                )}
              </div>
              {forWhom(d) && <div className="text-[11px] text-ink-3">{forWhom(d)}</div>}
              {discard.error &&
                discard.variables === id &&
                (isConflict(discard.error) ? (
                  <p role="alert" className="m-0 text-xs text-clip">
                    It can't be discarded: it is being made, or a take of it was already kept.
                  </p>
                ) : (
                  <PlainError className="mt-1" error={discard.error} title="couldn't discard it" />
                ))}
            </li>
          );
        })}
      </ul>
    </div>
  );
}
