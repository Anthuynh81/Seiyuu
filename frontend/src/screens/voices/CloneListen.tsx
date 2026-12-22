import { useEffect } from "react";

import { cloneDraftUrl } from "../../api/hooks";
import type { CloneDraftOut } from "../../api/types";
import { AuditionNotice } from "./AuditionNotice";
import { plainCloneNote } from "./newVoice";
import { useAuditionFlow } from "./useAuditionFlow";

/** Hear a clone before it is saved. One sample is asked for on arrival; a refusal only means it
    can't be heard now, never that it can't be saved. Mount it with key={draft_id}. */
export function CloneListen({ draft }: { draft: CloneDraftOut }) {
  const flow = useAuditionFlow({
    voiceId: draft.draft_id,
    engine: draft.engine,
    url: `${cloneDraftUrl(draft.draft_id)}/sample`,
  });
  useEffect(() => {
    // a timer, so StrictMode's rehearsal mount cancels its ask instead of making a second one
    const ask = setTimeout(() => flow.start(false), 0);
    return () => clearTimeout(ask);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- once per draft
  }, []);

  return (
    <>
      {draft.clone_note && <p className="mt-3 text-ink-2">{plainCloneNote(draft.clone_note)}</p>}
      {draft.transcript && <p className="mono mt-1 text-[12px] text-ink-3">“{draft.transcript}”</p>}
      {flow.phase === "making" && (
        <p role="status" className="mt-3 text-ink-2">
          making a sample to listen to… the first one can take a few minutes
        </p>
      )}
      <div className="mt-3">
        <AuditionNotice flow={flow} />
      </div>
      {flow.phase === "ready" && flow.takeUrl && (
        <audio controls autoPlay aria-label="sample" src={flow.takeUrl} className="mt-1 h-[30px] w-full" />
      )}
      {flow.phase === "idle" && (
        <button className="key quiet mt-1" onClick={() => flow.start(false)}>
          ▶ hear it
        </button>
      )}
    </>
  );
}
