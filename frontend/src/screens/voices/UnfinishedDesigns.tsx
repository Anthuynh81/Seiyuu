import { useState } from "react";

import { useBooks, useDiscardDesign, useUnfinishedDesigns } from "../../api/hooks";
import type { DesignOut } from "../../api/types";
import { PlainError, PlainErrorLine } from "../../components/PlainError";
import { designState, isConflict, whoFor } from "./newVoice";

/** Voices described earlier that no take was picked for: open one again, or discard it. In a
    character's window only that character's; otherwise all, each saying who it is for. */
export function UnfinishedDesigns({
  only,
  onOpen,
}: {
  only: { book_id: string; character_id: string } | null;
  onOpen: (designId: string) => void;
}) {
  const list = useUnfinishedDesigns();
  const books = useBooks();
  const discard = useDiscardDesign();
  const [asking, setAsking] = useState<string | null>(null);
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
  return (
    <div className="mb-3 border-b border-hairline pb-2">
      <div className="tag">Unfinished</div>
      <ul className="m-0 list-none p-0" aria-label="unfinished voices">
        {designs.map((d) => {
          const id = d.design_id;
          return (
            <li key={id} className="py-1.5" aria-label={d.name}>
              <div className="flex items-center gap-2 text-xs">
                <span className="min-w-0 flex-1 truncate" title={d.description}>
                  <b>{d.name}</b> <span className="text-ink-3">{d.description}</span>
                </span>
                <span className="flex-none text-ink-2">{designState(d)}</span>
                {asking === id ? (
                  <span className="flex-none">
                    discard for good?{" "}
                    <button
                      className="link"
                      autoFocus
                      disabled={discard.isPending}
                      onClick={() => discard.mutate(id, { onSettled: () => setAsking(null) })}
                    >
                      yes
                    </button>{" "}
                    /{" "}
                    <button className="link" disabled={discard.isPending} onClick={() => setAsking(null)}>
                      no
                    </button>
                  </span>
                ) : (
                  <span className="flex-none">
                    <button className="link" onClick={() => onOpen(id)}>
                      open
                    </button>{" "}
                    ·{" "}
                    <button
                      className="link"
                      disabled={d.live_job_id !== null}
                      title={d.live_job_id !== null ? "it can be discarded once it stops being made" : undefined}
                      onClick={() => {
                        discard.reset();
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
