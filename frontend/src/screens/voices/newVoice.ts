import { ApiError } from "../../api/client";
import type { DesignOut, VoiceFor } from "../../api/types";
import { NARRATOR_ROW } from "../../api/types";
import { explainFailure, failureOf } from "../../lib/glossary";

/** Pure helpers for the New voice window. */

/** The server's limits (api/schemas.py DesignCreate, the clone form). */
export const LIMITS = { name: 80, description: 500, line: 400, transcript: 2000 };

/** Who the voice is for, mid-sentence: "Alice", "the narrator". */
export const whoFor = (v: Pick<VoiceFor, "character_id" | "name">): string =>
  v.character_id === NARRATOR_ROW ? "the narrator" : v.name;

/** Where an unfinished design stands, in the list's few words. */
export function designState(d: DesignOut): string {
  if (d.live_job_id !== null) return "being made";
  if (d.incomplete) return "stopped early";
  return `${d.takes.length} take${d.takes.length === 1 ? "" : "s"} ready`;
}

/** The server's note on how it cloned, as a sentence without its shop words. */
export function plainCloneNote(note: string): string {
  const text = note
    .replace("your transcript", "the words you typed")
    .replace("its transcript", "the words heard in it")
    .replace(/couldn't transcribe the clip( \(.*\))?/, "the words in the clip couldn't be made out")
    .trim();
  return `${text.charAt(0).toUpperCase()}${text.slice(1)}${/[.!?]$/.test(text) ? "" : "."}`;
}

/** Did the server refuse the clip because it couldn't work out its words? Its message then ends
    by offering another engine, a choice this window doesn't have. */
export const clipNeedsWords = (err: unknown): boolean =>
  err instanceof ApiError && err.code === "invalid" && /or clone on /i.test(err.message);

export const isGone = (err: unknown): boolean => err instanceof ApiError && err.code === "not_found";

/** A refused cast that no second try can mend: who or what it was for is gone. A 404 is also how
    the server says a book's speakers were cleared, which can be mended. */
export function castTargetGone(err: unknown): "character" | "book" | null {
  const { id } = explainFailure(failureOf(err));
  if (id === "unknown_character") return "character";
  return id === "not_found" ? "book" : null;
}

/** Two requests on a design are refused with the general code "conflict" (which elsewhere
    means a series name is taken): the caller says what it means there. */
export const isConflict = (err: unknown): boolean => err instanceof ApiError && err.code === "conflict";
