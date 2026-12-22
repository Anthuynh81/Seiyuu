"""Clone drafts: a clone the user can hear before deciding to save it.

A draft is a real cloned voice, consent record and all, stored at
``{voices_dir}/_drafts/{draft_id}/`` (``reference.wav``, ``reference.txt``, ``meta.json`` with
voice_id ``_drafts/{draft_id}``, and ``audition.wav`` once it has been heard):

- the library lists ``*/meta.json`` one level deep, so a draft is never listed, and
  ``VoiceLibrary.load`` refuses it to everyone who did not ask for drafts;
- an engine reads ``{voices_dir}/{voice_id}/reference.wav``, so the one warm engine speaks a
  draft through the same code as every audition.

Saving publishes a draft as an ordinary library voice with the consent it was made under.
``meta.json`` is what makes a draft exist: it is removed first, so a draft is gone even when
Windows keeps one of its other files open.

Callers hold the voices mutex around everything here that writes.
"""

import os
import re
import secrets
import shutil
import threading
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from seiyuu.services.clone_transcript import TRANSCRIPT_NAME, bind_transcript
from seiyuu.services.common import ServiceError
from seiyuu.voices import ConsentAttestation, VoiceKind, VoiceLibrary, VoiceMeta
from seiyuu.voices.library import DRAFTS_DIR, sha256_file

DRAFT_ID_RE = re.compile(r"[0-9a-f]{12}")
DRAFT_MAX_AGE_SECONDS = 24 * 3600
AUDITION_NAME = "audition.wav"

# Drafts a sample is being made of right now. Changed only under the voices mutex.
_being_spoken: Counter[Path] = Counter()


class DraftNotFound(ServiceError):
    """No such draft: never made, saved already, discarded, or too old."""


def draft_library(voices_dir: Path) -> VoiceLibrary:
    return VoiceLibrary(voices_dir, drafts=True)


def draft_voice_id(voices_dir: Path, draft_id: str) -> str:
    """The voice id of an existing draft; :class:`DraftNotFound` for anything else."""
    if not DRAFT_ID_RE.fullmatch(draft_id):
        raise DraftNotFound(f"no clone draft {draft_id!r}")
    voice_id = f"{DRAFTS_DIR}/{draft_id}"
    if not draft_library(voices_dir).meta_path(voice_id).is_file():
        raise DraftNotFound(f"no clone draft {draft_id!r}; it was saved, discarded or expired")
    return voice_id


@contextmanager
def being_spoken(voices_dir: Path, draft_id: str, mutex: threading.Lock) -> Iterator[str]:
    """Keep a draft's files on disk while a sample is made of it; yields its voice id.

    Loading the engine takes about a minute, and the draft can be saved or discarded meanwhile.
    It is then gone at once for everyone else, but a worker that found its clip missing would
    count as broken and be restarted, loading the whole model again for nothing. So the files
    go when the sample is done."""
    with mutex:
        voice_id = draft_voice_id(voices_dir, draft_id)
        directory = draft_library(voices_dir).dir_for(voice_id)
        _being_spoken[directory] += 1
    try:
        yield voice_id
    finally:
        with mutex:
            _being_spoken[directory] -= 1
            if _being_spoken[directory] == 0:
                del _being_spoken[directory]
                if not (directory / "meta.json").is_file():
                    _remove(directory)


def publish_reference(clip: Path, reference: Path, *, attested: str | None = None) -> str:
    """Copy ``clip`` to ``reference`` and return its hash. The COPY is hashed and only then
    published, so a consent record made from it describes the bytes the library serves.
    ``attested`` is the hash an existing consent record names: any other clip is refused."""
    reference.parent.mkdir(parents=True, exist_ok=True)
    tmp = reference.with_name("reference.wav.part")
    shutil.copyfile(clip, tmp)
    sha = sha256_file(tmp)
    if attested is not None and sha != attested:
        tmp.unlink(missing_ok=True)
        raise ServiceError("the clip changed since consent was given for it; clone it again")
    os.replace(tmp, reference)
    return sha


def create_draft(
    voices_dir: Path,
    clip: Path,
    *,
    name: str,
    engine: str,
    attested_by: str,
    transcript: str | None,
) -> tuple[str, VoiceMeta]:
    """Store ``clip`` as a consent-bound draft on ``engine``; returns its id and meta."""
    draft_id = secrets.token_hex(6)
    voice_id = f"{DRAFTS_DIR}/{draft_id}"
    library = draft_library(voices_dir)
    reference = library.reference_path(voice_id)
    try:
        sha = publish_reference(clip, reference)
        meta = VoiceMeta(
            voice_id=voice_id,
            name=name,
            kind=VoiceKind.CLONED,
            engine=engine,
            reference_audio="reference.wav",
            consent_attested=True,
            consent=ConsentAttestation(attested_by=attested_by, reference_sha256=sha),
            source="user_upload",
            settings=bind_transcript(reference, sha, transcript, engine=engine),
        )
        library.save(meta)
    except BaseException:
        shutil.rmtree(reference.parent, ignore_errors=True)  # never half a draft
        raise
    return draft_id, meta


def save_draft(voices_dir: Path, draft_id: str, *, name: str | None = None) -> VoiceMeta:
    """Publish a draft as a library voice and remove the draft; returns the new voice's meta.

    The consent record moves over untouched (who, what, when), so the clip must still be the
    one it was given for, and the transcript the one the draft was heard with."""
    library = draft_library(voices_dir)
    draft = library.load(draft_voice_id(voices_dir, draft_id))
    source = library.dir_for(draft.voice_id)
    name = name or draft.name
    voice_id = library.new_voice_id(name)
    while library.dir_for(voice_id).exists():  # the random suffix is short
        voice_id = library.new_voice_id(name)
    reference = library.reference_path(voice_id)
    try:
        if draft.consent is None:
            raise ServiceError(f"clone draft {draft_id!r} has no consent record; clone it again")
        sha = publish_reference(
            library.reference_path(draft.voice_id),
            reference,
            attested=draft.consent.reference_sha256,
        )
        words = source / TRANSCRIPT_NAME
        text = words.read_text(encoding="utf-8").strip() if words.is_file() else None
        settings = bind_transcript(reference, sha, text or None, engine=draft.engine)
        if settings != draft.settings:
            raise ServiceError(
                f"clone draft {draft_id!r}: its transcript changed since it was made; "
                "clone it again"
            )
        heard = source / AUDITION_NAME
        if heard.is_file():
            shutil.copyfile(heard, reference.with_name(AUDITION_NAME))
        meta = draft.model_copy(update={"voice_id": voice_id, "name": name})
        library.save(meta)
    except BaseException:
        shutil.rmtree(reference.parent, ignore_errors=True)  # never half a voice
        raise
    _remove(source)
    return meta


def discard_draft(voices_dir: Path, draft_id: str) -> None:
    """Delete a draft; a draft that is already gone is fine, an id that is not one is not."""
    if not DRAFT_ID_RE.fullmatch(draft_id):
        raise DraftNotFound(f"no clone draft {draft_id!r}")
    _remove(Path(voices_dir) / DRAFTS_DIR / draft_id)


def purge_old_drafts(voices_dir: Path, *, now: float | None = None) -> None:
    """Delete the drafts nobody came back to, and at once what is left of those already let go
    (a file of theirs was in use when they were removed). Best effort: it never raises."""
    cutoff = (time.time() if now is None else now) - DRAFT_MAX_AGE_SECONDS
    try:
        entries = list((Path(voices_dir) / DRAFTS_DIR).iterdir())
    except OSError:  # no draft was ever made here
        return
    for directory in entries:
        if not DRAFT_ID_RE.fullmatch(directory.name):
            continue
        try:
            meta = directory / "meta.json"
            if not meta.is_file() or meta.stat().st_mtime < cutoff:
                _remove(directory)
        except OSError:
            continue


def _remove(directory: Path) -> None:
    try:
        (directory / "meta.json").unlink(missing_ok=True)
    except OSError:  # held open for a moment: the rest still goes, the purge comes back for it
        pass
    if directory not in _being_spoken:  # else :func:`being_spoken` finishes the job
        shutil.rmtree(directory, ignore_errors=True)
