import { useRef } from "react";

import { PlainError } from "../../components/PlainError";
import { clipNeedsWords, LIMITS } from "./newVoice";

/** What the Clone tab asks for. Held by the window, so it survives a tab switch and going
    back from the listen step. */
export interface CloneFields {
  file: File | null;
  transcript: string;
  permitted: boolean;
  attestedBy: string;
}

const sameFile = (a: File, b: File) =>
  a.name === b.name && a.size === b.size && a.lastModified === b.lastModified;

export function CloneForm({
  fields,
  onChange,
  error,
}: {
  fields: CloneFields;
  onChange: (patch: Partial<CloneFields>) => void;
  error: unknown;
}) {
  const picker = useRef<HTMLInputElement>(null);
  const browse = () => picker.current?.click();
  return (
    <>
      <label htmlFor="clone-file">a recording of the voice</label>
      <div className="flex gap-2">
        <input
          id="clone-file"
          type="text"
          readOnly
          value={fields.file?.name ?? ""}
          placeholder="choose a file…"
          onClick={browse}
        />
        <button className="key quiet" onClick={browse}>
          browse
        </button>
        <input
          ref={picker}
          type="file"
          accept="audio/*"
          aria-label="audio file"
          hidden
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (!file) return; // cancelling the picker keeps the one chosen before
            // the words and the permission belong to the recording, not to the form
            const another = fields.file !== null && !sameFile(fields.file, file);
            onChange(another ? { file, transcript: "", permitted: false } : { file });
          }}
        />
      </div>
      <div className="tag mt-1 normal-case tracking-[0.02em] text-ink-3">
        5 to 30 seconds of clear speech from one person
      </div>
      <label htmlFor="clone-transcript">what the clip says (optional)</label>
      <textarea
        id="clone-transcript"
        rows={2}
        maxLength={LIMITS.transcript}
        value={fields.transcript}
        onChange={(e) => onChange({ transcript: e.target.value })}
        placeholder="leave blank and Seiyuu listens for the words itself"
      />
      <div className="paper release slim">
        <div className="att">
          <input
            type="checkbox"
            id="att"
            checked={fields.permitted}
            onChange={(e) => onChange({ permitted: e.target.checked })}
          />
          <label htmlFor="att" className="attlbl m-0">
            I have the speaker's permission to clone this voice
          </label>
          <span className="mono ml-auto text-[11px] text-paper-ink-2">
            as{" "}
            <input
              type="text"
              aria-label="your name"
              value={fields.attestedBy}
              onChange={(e) => onChange({ attestedBy: e.target.value })}
              placeholder="your name"
              className="attname"
            />
          </span>
        </div>
      </div>
      {clipNeedsWords(error) ? (
        <div className="refusal mt-3" role="alert">
          <span className="tag">couldn't use that clip</span>
          <p>Use a clip with 5 to 30 seconds of clear speech, or type what it says above, then try again.</p>
        </div>
      ) : (
        <PlainError className="mt-3" error={error} title="couldn't clone" />
      )}
    </>
  );
}
