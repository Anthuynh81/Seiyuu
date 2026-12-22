"""Voice library: file-first I/O over voices/{voice_id}/ (meta.json is the truth).

No SQLite in M3 (matching the M1/M2 file-first convention). The consent gate lives here: a
cloned voice cannot be persisted (or, in M3 §6, rendered) without consent_attested=True.
"""

import hashlib
import re
import secrets
from pathlib import Path

from seiyuu.repository import atomic_write_text
from seiyuu.voices.models import VoiceKind, VoiceMeta


def sha256_file(path: Path) -> str:
    """Streaming sha256 of a file (reference clips can be minutes of WAV)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


_SLUG = re.compile(r"[^a-z0-9]+")
DRAFTS_DIR = "_drafts"  # voices_dir/_drafts/{id}/: clones being tried out, never listed


def is_draft_voice_id(voice_id: str) -> bool:
    return voice_id.startswith(f"{DRAFTS_DIR}/")


class VoiceLibraryError(Exception):
    """Loud voice-library failure (missing voice, consent not attested)."""


def slugify(name: str) -> str:
    return _SLUG.sub("_", name.casefold()).strip("_") or "voice"


class VoiceLibrary:
    """``drafts=True`` also loads clone drafts (``services/clone_draft.py``), which live one level
    deeper. Everyone else is refused one: a draft is deleted within a day, so nothing may be cast
    on it or rendered with it."""

    def __init__(self, voices_dir: Path, *, drafts: bool = False) -> None:
        self.voices_dir = Path(voices_dir)
        self._drafts = drafts

    def dir_for(self, voice_id: str) -> Path:
        return self.voices_dir / voice_id

    def meta_path(self, voice_id: str) -> Path:
        return self.dir_for(voice_id) / "meta.json"

    def reference_path(self, voice_id: str) -> Path:
        return self.dir_for(voice_id) / "reference.wav"

    def load(self, voice_id: str) -> VoiceMeta:
        path = self.meta_path(voice_id)
        if is_draft_voice_id(voice_id) and not self._drafts:
            raise VoiceLibraryError(f"voice {voice_id!r} is an unsaved clone draft; save it first")
        if not path.is_file():
            raise VoiceLibraryError(f"voice {voice_id!r} not found at {path}")
        meta = VoiceMeta.model_validate_json(path.read_text(encoding="utf-8"))
        if meta.voice_id != voice_id:
            # A hand-renamed/copied voice dir would make the cost estimator and the render
            # loop disagree on SegmentKeys (the money gate's core parity) — refuse loudly.
            raise VoiceLibraryError(
                f"voice directory {voice_id!r} contains meta.json for {meta.voice_id!r} "
                f"(directory renamed or copied by hand?); fix meta.json or the directory name"
            )
        return meta

    def save(self, meta: VoiceMeta) -> Path:
        if meta.kind is VoiceKind.CLONED and not meta.consent_attested:
            raise VoiceLibraryError(
                f"refusing to save cloned voice {meta.voice_id!r} without consent attestation"
            )
        return atomic_write_text(self.meta_path(meta.voice_id), meta.model_dump_json(indent=2))

    def verify_consent(self, meta: VoiceMeta) -> None:
        """Gate for cloned voices: consent must be attested, and when a structured record
        exists the reference audio on disk must hash-match it — consent binds to THE
        audio, not to a voice_id someone can swap files under. Metas that predate the
        record (bool only) are grandfathered. Call before any use of the clone (local
        synthesis or shipping reference.wav to a cloud engine)."""
        if meta.kind is not VoiceKind.CLONED:
            return
        if not meta.consent_attested:
            raise VoiceLibraryError(f"voice {meta.voice_id!r} (cloned) has no consent attestation")
        if meta.consent is None:
            return  # pre-M6a voice: bool-only consent, grandfathered
        reference = self.reference_path(meta.voice_id)
        if not reference.is_file():
            raise VoiceLibraryError(
                f"voice {meta.voice_id!r}: consent was attested for reference audio "
                f"but {reference} is missing"
            )
        if sha256_file(reference) != meta.consent.reference_sha256:
            raise VoiceLibraryError(
                f"voice {meta.voice_id!r}: reference.wav does not match its consent "
                f"attestation (the audio changed since consent was recorded); "
                f"re-clone the voice with fresh consent"
            )

    def list_voices(self) -> list[VoiceMeta]:
        if not self.voices_dir.is_dir():
            return []
        metas = []
        for d in sorted(self.voices_dir.iterdir()):
            if (d / "meta.json").is_file():
                metas.append(self.load(d.name))
        return metas

    def new_voice_id(self, name: str, *, suffix: str | None = None) -> str:
        """A slug from `name` + a short hex suffix, so voice_id != character_id and two voices
        can share a display name. `suffix` is injectable for deterministic tests."""
        return f"{slugify(name)}_{suffix or secrets.token_hex(2)}"
