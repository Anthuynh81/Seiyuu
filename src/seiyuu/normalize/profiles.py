"""Ordered, deterministic normalization transforms + per-engine profiles.

Number/word expansion is shared across engines (one spoken-word reference for M4 whisper
validation); profiles differ ONLY in punctuation handling, since Chatterbox's own punc_norm
already folds em-dashes/ellipses/curly quotes while Kokoro does not.
"""

import re
import unicodedata
from typing import TYPE_CHECKING

from seiyuu.normalize.numbers import (
    cardinal,
    expand_currency,
    expand_decades,
    expand_numbers,
    expand_ordinals,
    expand_percent,
    expand_roman_numerals,
    expand_times,
)

if TYPE_CHECKING:
    from seiyuu.normalize.lexicon import CompiledLexicon

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍﻿­"), None)
_WHITESPACE = re.compile(r"[ \t ]+")
_NEWLINES = re.compile(r"\s*\n\s*")

# Abbreviation/honorific expansion. Order matters (longer/qualified patterns first).
_ABBREVIATIONS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bMrs\.", re.I), "Missus"),
    (re.compile(r"\bMr\.", re.I), "Mister"),
    (re.compile(r"\bMs\.", re.I), "Miss"),
    (re.compile(r"\bDr\.", re.I), "Doctor"),
    (re.compile(r"\bProf\.", re.I), "Professor"),
    (re.compile(r"\bMt\.", re.I), "Mount"),
    (re.compile(r"\bRev\.", re.I), "Reverend"),
    (re.compile(r"\bCapt\.", re.I), "Captain"),
    (re.compile(r"\bGen\.", re.I), "General"),
    (re.compile(r"\bSgt\.", re.I), "Sergeant"),
    (re.compile(r"\bLt\.", re.I), "Lieutenant"),
    (re.compile(r"\be\.g\.", re.I), "for example"),
    (re.compile(r"\bi\.e\.", re.I), "that is"),
    (re.compile(r"\betc\.", re.I), "et cetera"),
    (re.compile(r"\bvs\b\.?", re.I), "versus"),  # trailing \b so vsync/vscode stay intact
    (re.compile(r"\bNo\.\s*(?=\d)", re.I), "Number "),
    (re.compile(r"&"), " and "),
]

# "St." is Street when it follows a capitalized word (Baker St.), else Saint (St. Paul).
_STREET_RE = re.compile(r"\b([A-Z][a-zA-Z]+)\s+St\.")
_SAINT_RE = re.compile(r"\bSt\.")


def _unicode_clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH)
    text = "".join(c for c in text if c == "\n" or unicodedata.category(c)[0] != "C")
    return text


def _abbreviations(text: str) -> str:
    text = _STREET_RE.sub(r"\1 Street", text)
    text = _SAINT_RE.sub("Saint", text)
    for pattern, repl in _ABBREVIATIONS:
        text = pattern.sub(repl, text)
    return text


# A dash/ellipsis run that opens the line (or its opening quote) followed by a bare "?"/"!"
# ("“……? No, not at all.”"). The comma fold would leave "“, ? No, …", and Kokoro voices that
# orphan "?" as a clause of its own: the line runs ~150 ms longer (measured on CPU, af_heart).
# The line start already pauses, so the run and its orphan marks are simply dropped. Needs a
# word after, so a wordless beat ("“……!? ……!!”") is never emptied.
_LEADING_ORPHAN = re.compile(
    # line start (whitespace is only stripped later), or just inside an opening quote/bracket
    # (kept)
    r"^\s*([“‘\"'«(\[]?)"
    r"\s*(?:\.{3,}|[—–])(?:\s*(?:\.{3,}|[—–]))*"  # the run (NFKC already made "…" dots)
    r"\s*[?!]+\s*(?=[^\W_])"  # the orphan marks, then a word
)


def _punctuation(text: str, *, mode: str) -> str:
    """Engine-aware dash/ellipsis handling. ``mode``: 'none' leaves them (Chatterbox folds
    them itself); 'comma' folds each to a ", " pause; 'kokoro' is 'comma' plus dropping a
    leading run that only carries an orphan "?"/"!" (see _LEADING_ORPHAN).

    Kokoro otherwise keeps the comma on purpose. Measured on real lines (CPU A/B): a native
    "… " between two words adds only ~13 ms of pause but draws the word before it out by a
    median 50 ms (up to 225 ms), the slow sound; a mark at the start or end of a line, or a
    stray ", ?" mid-line, measured the same as the comma.
    """
    if mode == "none":
        return text
    if mode == "kokoro":
        text = _LEADING_ORPHAN.sub(r"\1", text)
    # A pause the engine will honor; Chatterbox does this itself, so its profile skips it.
    text = re.sub(r"\s*[—–]\s*", ", ", text)  # em/en dash
    text = re.sub(r"\s*\.{3,}\s*|\s*…\s*", ", ", text)  # ellipsis
    return text


def _collapse_whitespace(text: str) -> str:
    return _WHITESPACE.sub(" ", _NEWLINES.sub(" ", text)).strip()


# profile -> options. `punct` is the _punctuation mode; every mode keeps the same words, so
# all engines share one spoken-word string -> one whisper-validation reference.
_PROFILES = {
    # 'default' also feeds whisper scoring and paid ElevenLabs text: keep it on the plain fold.
    "default": {"punct": "comma"},
    "kokoro": {"punct": "kokoro"},
    "chatterbox": {"punct": "none"},  # the engine's punc_norm folds these itself
    # IndexTTS-2 has no confirmed dash/ellipsis folding of its own, so keep the shared default
    # (fold to a comma pause). Explicit entry documents the decision; revisit if auditions show
    # it double-folds. The Kokoro-only cleanup was measured on Kokoro only, so it stays there.
    "indextts2": {"punct": "comma"},
    # Qwen3-TTS ignores ellipses and dashes entirely (upstream discussion #75: they make "absolutely
    # no difference"), so fold them to the comma pause it does honor — the shared default.
    "qwen3tts": {"punct": "comma"},
    # Breeze TTS 2 uses Qwen3-TTS's audio codec but a Gemma text tokenizer, so whether it honors
    # dashes and ellipses is unmeasured; the listening test that chose it fed it Qwen-normalized
    # text, so it starts from the same fold. It applies no text cleanup of its own, and it
    # PERFORMS parenthesized sounds such as "(sigh)" or "(laugh)" rather than reading them, so
    # those are left in the text on purpose (any other parenthesized phrase is folded, below).
    # Square brackets are its TAG syntax (a speaker tag "[S0]", sound events "[laugh]"), so text
    # inside them is not read: a real render (2026-11-10) spoke "[Cover]" as "Four", and dropped
    # "[Roulette Event]" and "[1st Place]" from the lines they open. A web novel's system
    # windows are written in exactly that form, so the brackets are removed and the words kept.
    # The full ghost-book render (2026-11-10) showed four more Breeze-only losses, each handled
    # below by a rewrite that keeps every word (see _breeze_text): a lower-case word opening the
    # line ("one- Stations…", "first Place : …") was skipped; most round-bracketed phrases that
    # are not a vocal event ("(Cheerful)", "(twelve hours)") were skipped; and a long unpunctuated
    # repeat ("Die Die Die …" x108, "Magic Bunny Zone" x11) ran away into babble on every take.
    "breeze": {"punct": "comma", "square_brackets": "drop", "breeze_text": True},
}

_SQUARE_BRACKETS = re.compile(r"[\[\]]")

# A list marker opening a line: "1- Stations…", "3) Keep…". Rewritten as "1. " so it reads as a
# numbered item ("One. Stations…") rather than a lower-case word glued to a dash.
_LIST_MARKER = re.compile(r"^(\s*)(\d{1,3})\s*[-–)]\s+(?=\S)", re.M)

# A countdown or duration, "00:00:07": beats between the numbers, or Breeze drops a "zero".
_COUNTDOWN = re.compile(r"(?<![\d:])\d{1,2}(?::\d{2}){2}(?![\d:])")

# Breeze's own vocal events (its README: "(laugh)", "(cough)", "(clears throat)", "(sigh)"). It
# PERFORMS these rather than reading them, so they stay in parentheses; every other
# parenthesized phrase is read as words between commas.
_VOCAL_EVENTS = frozenset(
    {"laugh", "laughs", "laughing", "cough", "coughs", "coughing", "clears throat", "sigh", "sighs"}
)
_ROUND = re.compile(r"\(([^()]*)\)")
# Where a line already pauses or stops, so a folded bracket adds no comma of its own.
_PAUSED = frozenset(".!?,;:“”‘’\"'«»")

# A word, or a group of up to three words, said ten or more times in a row with nothing between
# them. Breeze lost its place in both such runs of the ghost book ("Die" x108 became 71 s of
# babble, "Magic Bunny Zone" x11 became 21 s), while 8 x "beep" read fine; commas give it beats.
_REPEAT_RUN = re.compile(r"\b(\w+(?:\s+\w+){0,2}?)(?:\s+\1\b){9,}")  # smallest unit first


def _say_countdown(match: re.Match) -> str:
    return ", ".join(cardinal(int(part)) for part in match.group(0).split(":"))


def _list_markers(text: str) -> str:
    return _LIST_MARKER.sub(r"\1\2. ", text)


def _fold_round_brackets(text: str) -> str:
    """``(phrase)`` -> ``, phrase,``, without a comma where the line already starts, ends or
    pauses. Vocal events and wordless brackets ("(!)") are left as they are."""
    out = ""
    at = 0
    for m in _ROUND.finditer(text):
        inner = m.group(1).strip()
        if not any(c.isalnum() for c in inner) or inner.lower() in _VOCAL_EVENTS:
            continue
        head = (out + text[at : m.start()]).rstrip()
        tail = text[m.end() :].lstrip()
        if not head:
            lead = ""
        elif head[-1] in _PAUSED:
            lead = " "
        else:
            lead = ", "
        trail = "" if not tail or tail[0] in _PAUSED else ", "
        out = head + lead + inner + trail
        at = len(text) - len(tail)
    return out + text[at:]


def _comma_repeats(text: str) -> str:
    def beats(m: re.Match) -> str:
        unit = m.group(1)
        count = len(re.findall(rf"(?:^|\s){re.escape(unit)}\b", m.group(0)))
        return ", ".join([unit] * count)

    return _REPEAT_RUN.sub(beats, text)


def _capitalize_start(text: str) -> str:
    """Upper-case the line's first letter, unless a digit comes first."""
    for i, c in enumerate(text):
        if c.isdigit():
            return text
        if c.isalpha():
            return text[:i] + c.upper() + text[i + 1 :]
    return text


def _opens_with_digit(text: str) -> bool:
    """Whether the line's first letter-or-digit is a digit ("1- …", "[1st Place] …")."""
    return next((c.isdigit() for c in text if c.isalnum()), False)


def _breeze_text(text: str, *, digit_start: bool) -> str:
    text = _comma_repeats(_fold_round_brackets(text))
    # Only a line whose opening word the number pass wrote: a lower-case opening word in the
    # source ("trying not to look…", after a quote) read fine and keeps its cache key.
    return _capitalize_start(text) if digit_start else text


def profile_for(engine_id: str | None) -> str:
    return engine_id if engine_id in _PROFILES else "default"


def apply_profile(text: str, profile: str, *, lexicon: "CompiledLexicon | None" = None) -> str:
    opts = _PROFILES.get(profile, _PROFILES["default"])
    text = _unicode_clean(text)
    # F3 respell pass: right after NFKC + curly-quote folding (so terms match cleanly) and
    # BEFORE number/abbrev/punctuation, in the SHARED path so every engine gets the identical
    # spoken-word string (one whisper reference). IPA inside is Kokoro-only (see CompiledLexicon).
    if lexicon is not None:
        text = lexicon.apply(text, profile=profile)
    if opts.get("breeze_text"):
        text = _list_markers(text)  # before the numbers: it rewrites the digits' marker
    digit_start = _opens_with_digit(text)
    text = _abbreviations(text)
    text = expand_roman_numerals(text)
    text = expand_percent(text)
    text = expand_currency(text)
    text = expand_times(text)
    if opts.get("breeze_text"):
        text = _COUNTDOWN.sub(_say_countdown, text)
    text = expand_decades(text)
    text = expand_ordinals(text)
    text = expand_numbers(text)
    text = _punctuation(text, mode=opts["punct"])
    if opts.get("square_brackets") == "drop":
        # the marks only: every word stays, so the whisper reference is the same word string
        text = _SQUARE_BRACKETS.sub(" ", text)
    text = _collapse_whitespace(text)
    if opts.get("breeze_text"):
        text = _breeze_text(text, digit_start=digit_start)
    return text
