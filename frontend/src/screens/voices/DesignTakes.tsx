import type { useKeepDesignTake, useResumeDesign } from "../../api/hooks";
import type { DesignOut, DesignTakeOut, VoiceOut } from "../../api/types";
import { JobErrorText } from "../../components/JobErrorText";
import { PlainError } from "../../components/PlainError";
import { explainJobError } from "../../lib/jobErrors";
import { takeVerdict } from "./helpers";
import { isConflict, isGone } from "./newVoice";
import type { DesignRun } from "./useDesignRun";

/** The takes of one described voice: progress while they are made, then listen and keep one. */
export function DesignTakes({
  run,
  resume,
  keep,
  onKeep,
  saved,
}: {
  run: DesignRun;
  resume: ReturnType<typeof useResumeDesign>;
  keep: ReturnType<typeof useKeepDesignTake>;
  onKeep: (design: DesignOut, take: number) => void;
  /** the voice just made from a take, when the window stays open to say so */
  saved: VoiceOut | null;
}) {
  const { design, live } = run;
  if (!design) {
    if (isGone(run.error)) {
      return (
        <p role="alert" className="m-0 text-ink-2">
          These takes can't be found. They may have been discarded.
        </p>
      );
    }
    if (run.error) return <PlainError error={run.error} title="couldn't open the takes" />;
    return <p className="m-0 text-ink-3">Loading…</p>;
  }
  const none = design.takes.length === 0;
  return (
    <>
      <p className="m-0 text-ink-2">
        <b>{design.name}</b>: {design.description}
      </p>
      <p className="mono mt-1 text-[12px] text-ink-3">“{design.text}”</p>
      {live && (
        <p role="status" className="mt-2 text-ink-2">
          {run.progress || "waiting for the graphics card…"} ({design.takes.length} of{" "}
          {Math.max(design.takes_requested, design.takes.length + 1)} ready)
        </p>
      )}
      {!live && run.failed && (
        <div className="refusal mt-2" role="alert">
          <span className="tag">stopped</span>
          <JobErrorText explained={explainJobError(run.failed)} />
          {!none && <p className="joberr-fix">The takes it finished are still here.</p>}
        </div>
      )}
      {run.canResume && (
        <p className="mt-2 text-ink-2">
          {!run.failed && (none ? "This stopped before any take was made. " : "This stopped early. The finished takes are below. ")}
          <button className="link" disabled={resume.isPending} onClick={() => resume.mutate(design.design_id)}>
            {resume.isPending ? "starting…" : "make the missing takes"}
          </button>
        </p>
      )}
      {resume.error &&
        resume.variables === design.design_id &&
        !live &&
        (isConflict(resume.error) ? (
          <p role="alert" className="mt-2 text-ink-2">
            Nothing to start: the takes are being made already, or none are missing.
          </p>
        ) : (
          <PlainError className="mt-2" error={resume.error} title="couldn't start" />
        ))}
      <ul className="m-0 mt-2 list-none p-0" aria-label="takes">
        {design.takes.map((t) => {
          const mine = keep.variables?.designId === design.design_id && keep.variables.take === t.take;
          return (
            <TakeRow
              key={t.take}
              take={t}
              recommended={t.take === design.recommended}
              saving={mine && keep.isPending}
              locked={keep.isPending}
              error={mine ? keep.error : null}
              onKeep={() => onKeep(design, t.take)}
            />
          );
        })}
      </ul>
      {saved && (
        <p role="status" className="mt-2 text-ink-2">
          Saved <b>{saved.name}</b>. Cast it on any character.
        </p>
      )}
    </>
  );
}

function TakeRow({
  take,
  recommended,
  saving,
  locked,
  error,
  onKeep,
}: {
  take: DesignTakeOut;
  recommended: boolean;
  saving: boolean;
  locked: boolean;
  error: Error | null;
  onKeep: () => void;
}) {
  return (
    <li className="border-b border-hairline py-2 last:border-b-0" aria-label={`take ${take.take}`}>
      <div className="flex items-center gap-2">
        <b>take {take.take}</b>
        {recommended && <span className="tag">recommended</span>}
        <span className="text-[12px] text-ink-3">{takeVerdict(take)}</span>
        {take.kept_voice_id ? (
          <span className="ml-auto text-[12px] text-ink-2">kept</span>
        ) : (
          <button className="key ml-auto" disabled={locked} onClick={onKeep}>
            {saving ? "saving…" : "keep this one"}
          </button>
        )}
      </div>
      <audio controls preload="none" src={take.audio_url} className="mt-1 h-[30px] w-full" />
      {isConflict(error) ? (
        <p role="alert" className="m-0 mt-1 text-xs text-clip">
          Couldn't keep it: a voice with that name was being saved at the same moment. Try again.
        </p>
      ) : (
        <PlainError className="mt-1" error={error} title="couldn't keep it" />
      )}
    </li>
  );
}
