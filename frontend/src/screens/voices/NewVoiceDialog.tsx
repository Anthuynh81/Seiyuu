import { useEffect, useRef, useState } from "react";
import { Tab, TabList, TabPanel, Tabs } from "react-aria-components";

import {
  discardCloneDraft,
  useCastVoice,
  useCreateCloneDraft,
  useKeepDesignTake,
  useResumeDesign,
  useSaveCloneDraft,
  useStartDesign,
} from "../../api/hooks";
import type { CloneDraftOut, DesignOut, VoiceAssignment, VoiceFor, VoiceOut } from "../../api/types";
import { TalkDialog } from "../../components/Dialog";
import { PlainError } from "../../components/PlainError";
import { SCREENS } from "../../lib/glossary";
import { readStored, writeStored } from "../../lib/storage";
import { CloneForm, type CloneFields } from "./CloneForm";
import { CloneListen } from "./CloneListen";
import { DesignTakes } from "./DesignTakes";
import { castTargetGone, LIMITS, whoFor } from "./newVoice";
import { UnfinishedDesigns } from "./UnfinishedDesigns";
import { useDesignRun } from "./useDesignRun";

type Way = "describe" | "clone";
type Step = { at: "form" } | { at: "takes"; designId: string } | { at: "listen"; draft: CloneDraftOut };

/** One window that ends with a voice saved and, when it is for a character, cast on them.
    Describe: takes made from words, keep one. Clone: a clip, heard before it is saved.

    A clone draft lives only as long as the window (or until it is saved); a described voice
    outlives it and can be reopened. Casting is its own step after saving, so a refused cast
    is tried again on its own and nothing is ever saved twice. */
export function NewVoiceDialog({
  forCharacter,
  designId,
  onClose,
  onQuickDraft,
  onCast,
}: {
  /** description: how they sound. It may arrive after the window opens. */
  forCharacter?: { bookId: string; characterId: string; name: string; description?: string };
  /** open on this design's takes */
  designId?: string;
  onClose: () => void;
  onQuickDraft?: () => void;
  /** hears the book's saved cast after the new voice was cast, even when the page behind the
      window has moved to another book: compare the assignment's book_id */
  onCast?: (characterId: string, assignment: VoiceAssignment) => void;
}) {
  const windowFor: VoiceFor | null = forCharacter
    ? {
        book_id: forCharacter.bookId,
        character_id: forCharacter.characterId,
        name: forCharacter.name.slice(0, LIMITS.name),
      }
    : null;

  // every field lives here, not in its tab: a tab that isn't shown is unmounted
  const [step, setStep] = useState<Step>(designId ? { at: "takes", designId } : { at: "form" });
  const [way, setWay] = useState<Way>("describe");
  // the design last gone back from with nothing typed yet, in a window without a character of
  // its own: what is made next is for the same character, unless the user says otherwise
  const [leftDesign, setLeftDesign] = useState<DesignOut | null>(null);
  const formFor = windowFor ?? leftDesign?.for_character ?? null;
  // null: nothing typed yet, still the suggestion
  const [typedName, setTypedName] = useState<string | null>(null);
  const name = typedName ?? windowFor?.name ?? leftDesign?.name ?? "";
  const [typed, setTyped] = useState<string | null>(null);
  const description =
    typed ?? forCharacter?.description?.slice(0, LIMITS.description) ?? leftDesign?.description ?? "";
  const [line, setLine] = useState("");
  const [clone, setClone] = useState<CloneFields>(() => ({
    file: null,
    transcript: "",
    permitted: false,
    attestedBy: readStored("seiyuu.attestedBy") ?? "",
  }));

  const [discarded, setDiscarded] = useState(""); // the last voice discarded from the list, by name

  const start = useStartDesign();
  const resume = useResumeDesign();
  const keep = useKeepDesignTake();
  const makeDraft = useCreateCloneDraft();
  const saveDraft = useSaveCloneDraft();
  const cast = useCastVoice();
  const [saved, setSaved] = useState<{ voice: VoiceOut; target: VoiceFor | null } | null>(null);

  const run = useDesignRun(step.at === "takes" ? step.designId : null);
  // a reopened design belongs to the character it was started for, whatever window it is in
  const target = step.at === "takes" ? (run.design?.for_character ?? null) : formFor;

  // The unsaved draft goes with the window, however it goes (closed, left by browser Back).
  const draftId = useRef<string | null>(null);
  const open = useRef(true);
  const dropDraft = () => {
    if (draftId.current !== null) discardCloneDraft(draftId.current);
    draftId.current = null;
  };
  useEffect(() => {
    open.current = true;
    return () => {
      open.current = false;
      dropDraft();
    };
  }, []);

  /* The steps below are awaited, not chained through mutate() callbacks: those stop firing
     when the window goes away, which would leave a voice saved and quietly not cast. Each
     mutation keeps its own error for the screen, so a rejection needs nothing more here. */

  const castVoice = async (voice: VoiceOut, who: VoiceFor) => {
    const now = await cast
      .mutateAsync({ bookId: who.book_id, characterId: who.character_id, voiceId: voice.voice_id })
      .catch(() => null);
    if (now === null) return;
    onCast?.(who.character_id, now);
    if (open.current) onClose();
  };
  const finish = async (voice: VoiceOut, who: VoiceFor | null) => {
    setSaved({ voice, target: who });
    if (who) await castVoice(voice, who);
  };

  const keepTake = async (design: DesignOut, take: number) => {
    const voice = await keep
      .mutateAsync({ designId: design.design_id, take, name: design.name })
      .catch(() => null);
    if (voice !== null) await finish(voice, design.for_character);
  };

  const makeTakes = () =>
    start.mutate(
      {
        name: name.trim(),
        description: description.trim(),
        sample_text: line.trim() || undefined,
        takes: 3,
        for_character: formFor ?? undefined,
      },
      { onSuccess: (out) => setStep({ at: "takes", designId: out.design.design_id }) },
    );

  const cloneAndHear = async () => {
    if (!clone.file) return;
    writeStored("seiyuu.attestedBy", clone.attestedBy);
    const draft = await makeDraft
      .mutateAsync({
        file: clone.file,
        name: name.trim(),
        attestedBy: clone.attestedBy.trim(),
        transcript: clone.transcript,
      })
      .catch(() => null);
    if (draft === null) return;
    if (!open.current) {
      discardCloneDraft(draft.draft_id); // closed while the clip was still being read
      return;
    }
    draftId.current = draft.draft_id;
    saveDraft.reset();
    setStep({ at: "listen", draft });
  };

  const saveClone = async (id: string) => {
    draftId.current = null; // the server's to remove from here on
    const voice = await saveDraft.mutateAsync({ draftId: id, name: name.trim() }).catch(() => null);
    if (voice !== null) return finish(voice, formFor);
    draftId.current = id; // not saved: still ours
    if (!open.current) dropDraft();
  };

  const backToForm = () => {
    dropDraft();
    // only into an empty form: whatever was typed there before looking at these takes is another
    // voice, and must not end up on this design's character
    const untouched = typedName === null && typed === null && line === "" && clone.file === null;
    if (step.at === "takes" && !windowFor && untouched) setLeftDesign(run.design ?? null);
    setStep({ at: "form" });
  };

  const notForThem = () => {
    setTypedName(name);
    setTyped(description);
    setLeftDesign(null);
  };

  // a save or a cast under way decides what the window says next: don't let it be closed
  const settling = keep.isPending || saveDraft.isPending || cast.isPending;
  const named = name.trim() !== "";
  const starting = start.isPending || makeDraft.isPending;
  const gone = castTargetGone(cast.error); // "try again" turns into "done"
  const stage = {
    step: saved?.target ? (gone ? "gone" : "cast") : saved && step.at === "listen" ? "saved" : step.at === "takes" && !run.design ? "reading" : step.at,
    busy: settling || starting || resume.isPending,
  };
  const title = target ? `New voice for ${whoFor(target)}` : "New voice";
  const nameField = (
    <>
      <label htmlFor="new-voice-name">voice name</label>
      <input
        id="new-voice-name"
        type="text"
        maxLength={LIMITS.name}
        value={name}
        onChange={(e) => setTypedName(e.target.value)}
        placeholder="Old janitor"
      />
    </>
  );

  // saved, but its character doesn't have it yet: only the cast is left to do
  if (saved?.target) {
    const who = whoFor(saved.target);
    const { voice, target: castFor } = saved;
    return (
      <TalkDialog
        {...stage}
        title={`New voice for ${who}`}
        onClose={onClose}
        dismissable={!settling}
        footer={
          gone ? (
            <button key="cast-done" className="key" onClick={onClose}>
              done
            </button>
          ) : (
            <>
              <button key="cast-close" className="key quiet" disabled={settling} onClick={onClose}>
                close
              </button>
              <button key="cast-again" className="key" disabled={settling} onClick={() => void castVoice(voice, castFor)}>
                {cast.isPending ? "casting…" : "try again"}
              </button>
            </>
          )
        }
      >
        <p role="status" className="m-0 text-ink-2">
          Saved <b>{voice.name}</b> to your voices.{" "}
          {gone === "character"
            ? `${who} is no longer in this book's cast. Pick the voice for anyone on ${SCREENS.review}.`
            : gone === "book"
              ? "The book is no longer in your library. Pick the voice for anyone in another book."
              : cast.error
                ? `It isn't ${who}'s voice yet.`
                : `Casting it for ${who}…`}
        </p>
        {!gone && <PlainError className="mt-3" error={cast.error} title="not cast yet" />}
      </TalkDialog>
    );
  }

  if (step.at === "takes") {
    return (
      <TalkDialog
        {...stage}
        title={title}
        onClose={onClose}
        dismissable={!settling}
        footer={
          <>
            {!saved && (
              <button key="takes-back" className="key quiet" disabled={settling} onClick={backToForm}>
                back
              </button>
            )}
            <button key="takes-close" className="key" disabled={settling} onClick={onClose}>
              {run.live ? "close (keeps going)" : saved ? "done" : "close"}
            </button>
          </>
        }
      >
        <DesignTakes
          key={step.designId}
          run={run}
          resume={resume}
          keep={keep}
          onKeep={(design, take) => void keepTake(design, take)}
          saved={saved?.voice ?? null}
        />
      </TalkDialog>
    );
  }

  if (step.at === "listen") {
    const { draft } = step;
    return (
      <TalkDialog
        {...stage}
        title={title}
        onClose={onClose}
        dismissable={!settling}
        footer={
          saved ? (
            <button key="saved-done" className="key" onClick={onClose}>
              done
            </button>
          ) : (
            <>
              <button key="listen-back" className="key quiet" disabled={settling} onClick={backToForm}>
                try a different clip
              </button>
              <button
                key="listen-save"
                className="key"
                disabled={settling || !named}
                onClick={() => void saveClone(draft.draft_id)}
              >
                {saveDraft.isPending ? "saving…" : "save voice"}
              </button>
            </>
          )
        }
      >
        {saved ? (
          <p role="status" className="m-0 text-ink-2">
            Saved <b>{saved.voice.name}</b>. Cast it on any character.
          </p>
        ) : (
          <>
            {nameField}
            <CloneListen key={draft.draft_id} draft={draft} />
            <PlainError className="mt-3" error={saveDraft.error} title="couldn't save it" />
          </>
        )}
      </TalkDialog>
    );
  }

  const canDescribe = named && description.trim().length >= 3 && !starting;
  const canClone = named && clone.file !== null && clone.permitted && clone.attestedBy.trim() !== "" && !starting;
  return (
    <TalkDialog
      {...stage}
      title={title}
      onClose={onClose}
      footer={
        <>
          <button key="form-cancel" className="key quiet" onClick={onClose}>
            cancel
          </button>
          {way === "describe" ? (
            <button key="form-make" className="key" disabled={!canDescribe} onClick={makeTakes}>
              {start.isPending ? "starting…" : "make 3 takes"}
            </button>
          ) : (
            <button key="form-clone" className="key" disabled={!canClone} onClick={() => void cloneAndHear()}>
              {makeDraft.isPending ? "cloning…" : "clone and hear it"}
            </button>
          )}
        </>
      }
    >
      {nameField}
      {!windowFor && formFor && (
        <p className="m-0 mt-2 text-xs text-ink-2">
          It will be {whoFor(formFor)}'s voice.{" "}
          <button className="link" onClick={notForThem}>
            not for {whoFor(formFor)}
          </button>
        </p>
      )}
      <p role="status" className="sr-only">
        {discarded && `Discarded ${discarded}.`}
      </p>
      <Tabs selectedKey={way} onSelectionChange={(key) => setWay(key as Way)}>
        <TabList aria-label="how to make the voice" className="modewrap mb-1 mt-3.5">
          <Tab id="describe" className={tabClass}>
            Describe
          </Tab>
          <Tab id="clone" className={tabClass}>
            Clone
          </Tab>
        </TabList>
        {/* what was sent stays as sent while the reply is on its way */}
        <TabPanel id="describe" className="pt-2 outline-none">
          <fieldset disabled={starting} className="m-0 min-w-0 border-0 p-0">
            <UnfinishedDesigns
              only={windowFor}
              onOpen={(id) => setStep({ at: "takes", designId: id })}
              onDiscarded={(d) => {
                setDiscarded(d.name);
                if (leftDesign?.design_id === d.design_id) setLeftDesign(null);
              }}
            />
            <label htmlFor="design-description">describe the voice</label>
            <textarea
              id="design-description"
              rows={3}
              maxLength={LIMITS.description}
              value={description}
              onChange={(e) => setTyped(e.target.value)}
              placeholder="A gruff man in his sixties, slow and tired, a little hoarse"
            />
            <label htmlFor="design-sample">a line for it to say (optional)</label>
            <textarea
              id="design-sample"
              rows={2}
              maxLength={LIMITS.line}
              value={line}
              onChange={(e) => setLine(e.target.value)}
              placeholder="leave blank for a neutral line; a line in the character's style helps"
            />
            <div className="tag mt-2 normal-case tracking-[0.02em] text-ink-3">
              uses the graphics card: up to a few minutes to load, then a few seconds per take
            </div>
            <PlainError className="mt-3" error={start.error} title="couldn't start" />
          </fieldset>
        </TabPanel>
        <TabPanel id="clone" className="pt-2 outline-none">
          <fieldset disabled={starting} className="m-0 min-w-0 border-0 p-0">
            <CloneForm
              fields={clone}
              onChange={(patch) => setClone((cur) => ({ ...cur, ...patch }))}
              error={makeDraft.error}
            />
          </fieldset>
        </TabPanel>
      </Tabs>
      {onQuickDraft && (
        <button className="link mt-4 text-xs text-ink-3" onClick={onQuickDraft}>
          Quick draft (Kokoro)…
        </button>
      )}
    </TalkDialog>
  );
}

const tabClass = ({ isSelected }: { isSelected: boolean }) => `chap cursor-pointer ${isSelected ? "on" : ""}`;
