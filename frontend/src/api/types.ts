/* TypeScript mirrors of the M6b API schemas (src/seiyuu/api/schemas.py). Only what the
   built screens consume — grown per section, never speculatively. */

export interface ErrorEnvelope {
  error: { code: string; message: string; detail: unknown };
}

export type JobState = "queued" | "running" | "succeeded" | "failed" | "canceled";
export type JobKind = "ingest" | "attribute" | "render" | "assemble" | "master" | "warmup" | "design" | "describe_cast" | "design_cast";

export interface JobOut {
  job_id: string;
  book_id: string;
  kind: JobKind;
  state: JobState;
  progress_text: string;
  error: string | null;
  cancel_requested: boolean;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  is_terminal: boolean;
  params: Record<string, unknown> | null;
}

export interface JobsOut {
  jobs: JobOut[];
}

export interface ActiveJobSummary {
  job_id: string;
  kind: JobKind;
  state: "queued" | "running";
}

export interface BookCard {
  book_id: string;
  title: string | null;
  authors: string[];
  ingested: boolean;
  attributed: boolean;
  assigned: boolean;
  rendered: boolean;
  assembled: boolean;
  mastered: boolean;
  active_job: ActiveJobSummary | null;
}

export interface BooksOut {
  books: BookCard[];
}

// -- per-book pronunciation lexicon ----------------------------------------------------------

/** One pronunciation override. `respelling` is spoken on every engine; `ipa` (optional) is
    honored ONLY on the Kokoro profile and ignored on validated engines. */
export interface LexiconEntry {
  term: string;
  respelling: string;
  ipa: string | null;
  note: string | null;
  case_sensitive: boolean;
}

export interface SuggestedTerm {
  term: string;
  count: number;
  sample: string;
}

export interface LexiconOut {
  book_id: string;
  schema_version: number;
  entries: LexiconEntry[];
  suggestions: SuggestedTerm[];
}

export interface LexiconSaved {
  book_id: string;
  schema_version: number;
  entries: LexiconEntry[];
  affected_blocks: number;
  total_speakable_blocks: number;
}

export interface LexiconPreviewOut {
  affected_blocks: number;
  total_speakable_blocks: number;
}

/** F3 (v1.1): one ADVISORY LLM-proposed grapheme respelling. The user accepts it into the
    lexicon (which stays the deterministic source of truth); the LLM never writes it. */
export interface RespellSuggestion {
  term: string;
  respelling: string;
  note: string | null;
}

export interface RespellSuggestOut {
  provider: string;
  model: string;
  suggestions: RespellSuggestion[];
}

// -- delete a book (F3) ----------------------------------------------------------------------

/** DELETE /api/books/{id} success — what was actually torn down. */
export interface BookDeletedOut {
  book_id: string;
  output_removed: boolean;
  books_removed: boolean;
  jobs_rows_deleted: number;
  paid_segments_discarded: number;
}

/** 402 payment_confirmation_required detail: the paid cloud renders a delete would
    discard. Re-send the DELETE with confirm_paid=true to proceed. */
export interface PaidArtifacts {
  paid_segment_count: number;
  engines: string[];
  paid_voice_ids: string[];
  estimated_usd: number | null;
}

export interface IngestResponse {
  book: Omit<BookCard, "active_job">;
  chapters: number;
  blocks: number;
  skipped_items: string[];
  dropped_sections: string[];
}

/** What useIngest resolves to: the response plus whether the server answered 200 (these exact
    bytes were already in the library) rather than 201 (newly added). */
export interface IngestResult extends IngestResponse {
  already_in_library: boolean;
}

export interface ChapterSummary {
  index: number;
  title: string;
  blocks: number;
  speakable_blocks: number;
}

export interface FileDownload {
  url: string;
  bytes: number;
}

export interface ChapterDownload extends FileDownload {
  index: number;
}

/** BookDetail.cover and the PUT /cover response (mirrors CoverOut in schemas.py). */
export interface CoverOut {
  content_type: string;
  bytes: number;
}

export interface BookDetail {
  status: Omit<BookCard, "active_job">;
  chapters: ChapterSummary[] | null;
  runtime_estimate_seconds: number | null;
  active_job: ActiveJobSummary | null;
  recent_jobs: JobOut[];
  downloads: { m4b: FileDownload | null; chapter_mp3s: ChapterDownload[] };
  cover: CoverOut | null;
}

export type RenderMode = "multivoice" | "single";

/** Per-mode manifest archive identity (manifest.single.json / manifest.multi.json). NOT the
    render-request RenderMode: the request says "multivoice", the archives say "multi". */
export type ArchivedRenderMode = "single" | "multi";

export interface CostEstimateOut {
  total_usd: number;
  paid_segments: number;
  cached_segments: number;
  free_segments: number;
  fingerprint: string;
  assignment_hash: string | null;
  mode: RenderMode;
  chapters: number[];
  edit_warnings: string[];
}

export interface QuoteResponse {
  token: string;
  book_id: string;
  chapters: number[];
  total_usd: number;
  paid_segments: number;
  fingerprint: string;
  assignment_hash: string | null;
  issued_at: number;
  expires_at: number;
  ttl_seconds: number;
  max_usd_ceiling: number;
}

export interface RenderRequest {
  mode: RenderMode;
  chapters?: number[];
  cost_token?: string;
  confirm_full?: boolean;
  single?: { engine?: string; voice?: string; speed?: number; seed?: number };
  // F2b: per-render emotion override (undefined -> the server default cfg.apply_emotion)
  apply_emotion?: boolean;
  // Re-render: bypass the segment cache for the in-scope chapters, re-synthesizing even a
  // cache HIT. Must match the force value the estimate/quote were computed with.
  force?: boolean;
}

export interface RenderSummaryOut {
  book_id: string;
  mode: RenderMode;
  // one-narrator recordings: the voice that read it (null for a full cast). Optional only so
  // slim fixtures can omit it; the server always sends it.
  voice_id?: string | null;
  chapters: { index: number; title: string; segments: number; duration_seconds: number }[];
  total_seconds: number;
  voices_used: Record<string, { engine: string; engine_model_version: string; kind: string }>;
  validation_failures: number;
  /** canonical hash of the cast this multivoice render was built with (null for single voice);
      compare to the current CostEstimateOut.assignment_hash to detect a cast change since render */
  rendered_assignment_hash: string | null;
  /** which mode's archive manifest.json (everything above describes it) points at */
  active_mode: ArchivedRenderMode;
  /** modes with an activatable render on disk, canonical (single, multi) order */
  available_modes: ArchivedRenderMode[];
}

export interface ValidationRow {
  chapter_index: number;
  block_id: string;
  segment_index: number;
  voice_id: string | null;
  ok: boolean;
  score: number;
  expected: string;
  transcript: string;
  synth_attempts: number;
  /** plain-words reason a verdict failed ("wrong number: ..."); absent/null for passes and
   *  verdicts stored before the content-aware scorer */
  reason?: string | null;
}

export interface ValidationReportOut {
  validated_segments: number;
  validation_failures: number;
  results: ValidationRow[];
}

// -- character review ----------------------------------------------------------------------

export interface CharacterSummary {
  id: string;
  name: string;
  aliases: string[];
  gender: string | null;
  age_hint: string | null;
  line_count: number;
  sample_lines: string[];
  first_appearance: string | null; // block id like "ch013_b0042"
}

export interface FlaggedBlock {
  block_id: string;
  chapter_index: number;
  reason: string;
}

export interface CharactersOverview {
  book_id: string;
  provider_id: string;
  model_id: string;
  prompt_version: string;
  narration_segments: number;
  low_confidence_segments: number;
  /** quoted spans nobody attributed — narrator-voiced, surfaced apart from narration */
  unattributed_quote_segments: number;
  confidence_threshold: number;
  characters: CharacterSummary[];
  flagged: FlaggedBlock[];
  notes: string[];
  edit_warnings: string[];
}

export interface SegmentRow {
  block_id: string;
  segment_index: number;
  type: "narration" | "dialogue" | "thought";
  speaker: string | null;
  speaker_name: string | null;
  text: string;
  confidence: number;
  /** speaker is null but the text is a quoted span — an unattributed quote, not narration */
  unattributed_quote: boolean;
  has_audio: boolean;
  audio_segment: number | null; // ?segment= index for the audio route; null = no timing
  duration_seconds: number | null;
  voice_id: string | null; // the voice that actually rendered this row's audio
  audio_key: string | null; // wav SegmentKey hash — render identity + cache-buster
}

export interface SegmentBrowserOut {
  chapter_index: number;
  title: string;
  segments: SegmentRow[];
  edit_warnings: string[];
}

// -- per-segment emotion (Phase 1 F2) --------------------------------------------------------

/** The closed, quantized emotion taxonomy the v5/v6 attribution prompt emits (mirrors
    `EmotionLabel` in attribute/models.py). NEUTRAL degrades to no render override. */
export type EmotionLabel = "neutral" | "happy" | "sad" | "angry" | "fearful" | "tender" | "tense";

/** One dialogue segment's emotion tag. `intensity` is a 3-level scale (1=low … 3=high). */
export interface EmotionVerdict {
  label: EmotionLabel;
  intensity: number;
}

/** Minimal view of GET /api/books/{id}/attribution — only what the Review screen reads to
    surface per-segment emotion. `segment_emotions` is index-aligned to `segments` (both are
    regenerated together in the same attribution.json, so they can never desync); it is empty
    on a pre-emotion (v3/v4) report, which the UI treats as "no tags". */
export interface AttributionSegmentView {
  block_id: string;
}

export interface AttributedChapterView {
  index: number; // 1-based
  segments: AttributionSegmentView[];
  segment_emotions: (EmotionVerdict | null)[];
}

export interface AttributionReportView {
  chapters: AttributedChapterView[];
}

export interface AttributionOut {
  report: AttributionReportView;
  edit_warnings: string[];
}

// -- word-exact read-along (F2) --------------------------------------------------------------

/** One whisper-timed spoken token, seconds within the clip's wav. */
export interface WordTiming {
  start: number;
  end: number;
  word: string;
}

/** GET /api/books/{id}/segments/{block_id}/words?segment=N — whisper word timings for one
    rendered wav. 404 (scene break / not-yet-rendered / missing wav) degrades to the
    length-interpolated fallback. */
export interface SegmentWords {
  words: WordTiming[];
  audio_duration: number;
  source: string;
}

/** GET /api/books/{id}/chapters/{n}/words — batch read-along timings for one chapter,
    keyed `${block_id}:${segment}`. Clips the server omitted (missing wav / failed
    alignment) keep the interpolated fallback. */
export interface ChapterWordsOut {
  book_id: string;
  chapter: number;
  words: Record<string, SegmentWords>;
}

export type EditRequest =
  | { op: "rename"; character_id: string; new_name: string }
  | { op: "merge"; loser_id: string; winner_id: string }
  | { op: "reassign"; block_id: string; segment_index: number; speaker: string | null }
  // F2a: set (verdict) or clear (null) one segment's emotion overlay
  | { op: "set_emotion"; block_id: string; segment_index: number; emotion: EmotionVerdict | null };

export interface EditLog {
  version: number;
  ops: Record<string, unknown>[];
}

// -- casting (voice assignment) --------------------------------------------------------------

export interface VoiceAssignment {
  schema_version: number;
  book_id: string;
  stage: "draft" | "final";
  narrator_voice_id: string;
  assignments: Record<string, string>; // character_id -> voice_id
  thought_voice_id: string | null; // null = thoughts use the speaker's own voice
  created_at: string;
}

export interface AssignmentDraftResponse {
  assignment: VoiceAssignment;
  created_voice_ids: string[];
  edit_warnings: string[];
}

export type CastStrategy = "hash" | "smart";

/** Kokoro accent family for voices the caster makes: "a" American, "b" British English. */
export type CastAccent = "a" | "b";

export interface SuggestCastResponse {
  assignment: VoiceAssignment;
  would_create_voice_ids: string[];
  would_recast_voice_ids: string[];
  edit_warnings: string[];
}

export interface AssignmentWrite {
  stage: "draft" | "final";
  narrator_voice_id: string;
  assignments: Record<string, string>;
  thought_voice_id: string | null;
}

// -- series / library voice consistency (F5) -------------------------------------------------

/** One declared series. `voice_links` maps a cross-book identity key (casefolded canonical
    name) -> library voice_id; `book_ids` is a plain membership list. Cross-book matching is
    scoped to THIS series only — there is no global name match. */
export interface Series {
  series_id: string;
  name: string;
  book_ids: string[];
  voice_links: Record<string, string>; // identity_key -> voice_id
}

export interface SeriesListOut {
  series: Series[];
}

/** A within-series name match surfaced for the user to CONFIRM (never auto-applied). Character
    `character_id` in the joining book matches an existing link. `voice_exists` is false when the
    linked voice was deleted — the UI shows it unavailable and it can't be inherited. */
export interface LinkSuggestion {
  character_id: string;
  canonical_name: string;
  identity_key: string;
  voice_id: string;
  voice_exists: boolean;
}

export interface LinkSuggestionsOut {
  series_id: string;
  book_id: string;
  suggestions: LinkSuggestion[];
}

/** Result of an explicit save-to-series write-back: the updated series plus the identity keys
    that were added or updated by folding the book's cast in. */
export interface SaveCastOut {
  series: Series;
  linked_keys: string[];
}

// -- voice studio --------------------------------------------------------------------------

export interface VoiceOut {
  voice_id: string;
  name: string;
  kind: "preset" | "blend" | "cloned";
  engine: string;
  preset_id: string | null;
  blend: { preset_id: string; weight: number }[] | null;
  reference_audio: string | null;
  seed: number;
  consent_attested: boolean;
  consent: { attested_by: string; reference_sha256: string; attested_at: string } | null;
  tags: string[]; // free-form; auto-cast stamps ["auto", book_id]
  created_at: string;
  has_audition: boolean;
}

/** POST /api/voices/{id}/engine: the voice on its new engine, what it was on, one plain
    sentence, and the books whose casting uses it (record them again to hear the new engine). */
export interface VoiceEngineOut extends VoiceOut {
  previous_engine: string;
  note: string;
  books: string[];
}

/** POST /api/voices/clone: a Qwen clone also says, in one sentence, whether it bound the clip's
    transcript (closer cloning) or clones from the sound alone, and why. */
export interface ClonedVoiceOut extends VoiceOut {
  clone_note: string | null;
}

/** Qwen-first casting: the per-book cast plan (GET/PUT /api/books/{id}/cast-plan). */
export const NARRATOR_ROW = "__narrator__";

export interface PlanRow {
  character_id: string; // NARRATOR_ROW for the narrator
  name: string;
  line_count: number;
  gender: string | null;
  age: string | null;
  description: string; // voice only; becomes the VoiceDesign prompt
  sample_lines: string[];
  sample_index: number;
  same_as: string | null; // share this row's voice; designs nothing
  keep_current: boolean; // skip designing; keep today's voice
  takes: number;
  edited: boolean;
  drafted_by: string | null;
  design_id: string | null;
  voice_id: string | null;
}

export interface CastPlan {
  book_id: string;
  provider_id: string;
  model_id: string;
  prompt_version: string;
  first_person: boolean;
  protagonist_suggestion: string | null;
  narrator: PlanRow;
  rows: PlanRow[];
  notes: string[];
  delivery: Delivery;
}

/** How a book's lines are spoken on a Breeze voice: an instruction per kind of line. The
    multivoice render reads it, and it is part of a Breeze line's cache key. An empty text
    means the plain voice for that kind of line. */
export interface Delivery {
  enabled: boolean;
  inner_voice: string; // narration in a first-person book, and thoughts
  narration: string; // narration in a third-person book
  dialogue: string;
}

export type DeliveryUpdate = Partial<Delivery>;

/** Longest instruction the server accepts (voices/delivery.py MAX_INSTRUCTION_CHARS). */
export const MAX_INSTRUCTION_CHARS = 300;

export interface RowUpdate {
  character_id: string;
  description?: string;
  sample_index?: number;
  same_as?: string;
  clear_same_as?: boolean;
  keep_current?: boolean;
  gender?: string;
  age?: string;
}

export interface CastDesignedOut {
  plan: CastPlan;
  assignment: VoiceAssignment;
}

/** A clone that can be heard before it is saved (POST /api/voices/clone/drafts). It is not in
    the library until it is saved; one never saved or discarded is purged after a day. */
export interface CloneDraftOut {
  draft_id: string;
  name: string;
  engine: string;
  transcript: string | null; // what the clip was taken to say; null = cloned from the sound alone
  clone_note: string | null;
  sample_url: string | null;
}

/** Who a new voice is for. `character_id` is NARRATOR_ROW for the narrator. */
export interface VoiceFor {
  book_id: string;
  character_id: string;
  name: string;
}

/** Voice design (Qwen3-TTS VoiceDesign): POST /api/designs and friends. */
export interface DesignCreate {
  name: string;
  description: string;
  sample_text?: string;
  takes?: number;
  for_character?: VoiceFor;
}

export interface DesignTakeOut {
  take: number;
  seconds: number;
  wpm: number;
  in_pace: boolean; // comfortable listening pace
  ok: boolean; // passed the speech check
  score: number;
  reason: string | null;
  audio_url: string;
  kept_voice_id: string | null;
}

export interface DesignOut {
  design_id: string;
  name: string;
  description: string;
  text: string; // the line every take speaks
  takes_requested: number;
  takes: DesignTakeOut[];
  recommended: number | null;
  created_at: string | null; // null on designs from before it was recorded
  for_character: VoiceFor | null;
  live_job_id: string | null; // the queued/running job making its takes
  incomplete: boolean; // takes are missing: POST /api/designs/{id}/resume makes them
}

/** GET /api/designs: the ones still waiting for a take to be picked, newest first. */
export interface DesignsOut {
  designs: DesignOut[];
}

export interface DesignStartedOut {
  design: DesignOut;
  job: JobOut;
}

export interface VoiceListOut {
  voices: VoiceOut[];
  unreadable: { voice_id: string; error: string }[];
}

export type VoiceCreate =
  | { kind: "preset"; name: string; engine: string; preset_id: string; seed?: number; voice_id?: string }
  | {
      kind: "blend";
      name: string;
      /** Manual mix: ≥2 layers, weights are ratios (server-normalized). Omit for the auto recipe. */
      components?: { preset_id: string; weight: number }[];
      gender?: string | null;
      accent?: "a" | "b";
      /** carry the source voice's seed when duplicating so the copy starts identical-sounding */
      seed?: number;
      voice_id?: string;
    };

export interface AuditionOut {
  voice_id: string;
  duration_seconds: number;
  cost_usd: number;
  audition_url: string;
}

export interface VoiceReferencesOut {
  voice_id: string;
  references: { book_id: string; role: string }[];
}

export interface CloudSlotsOut {
  max_slots: number;
  count: number;
  slots: { voice_id: string; cloud_id: string; seq: number }[];
}

export interface EngineVoicesOut {
  engine_id: string;
  voices: {
    id: string;
    name: string;
    language: string | null;
    gender: string | null;
    description: string | null;
  }[];
}

export interface AttributionDefaults {
  provider: string;
  model: string;
  anthropic_model: string;
  prompt_version: string;
  hybrid: boolean;
}

/** Slim view of GET /api/system — only what screens consume. */
export interface SystemStatusOut {
  attribution: AttributionDefaults;
  keys: { anthropic_configured: boolean; elevenlabs_configured: boolean };
  apply_emotion: boolean; // F2b: server default for the per-render emotion toggle
  // the engine a new clone gets when none is picked: "breeze" where it is set up on the
  // server, else "qwen3tts"; optional only so slim test fixtures can omit it
  default_clone_engine?: string;
  // server limits; optional only so slim test fixtures can omit it (the server always sends it)
  limits?: {
    // a whole-book render over this many speakable paragraphs needs confirm_full=true
    full_render_confirm_blocks: number;
  };
}

export interface OllamaStatus {
  base_url: string;
  reachable: boolean | null; // null = not probed (only ?probe=true reaches out)
  // probe-only: is the configured attribution model pulled? null = not probed / tags unreadable
  model_installed?: boolean | null;
}

/** Full GET /api/system?probe=true — the health pill and setup checklist read this. */
export interface SystemProbeOut extends SystemStatusOut {
  gpu_resident: string | null;
  active_job: JobOut | null;
  queued_jobs: number;
  audition_in_flight: boolean;
  ffmpeg_available: boolean;
  ollama: OllamaStatus;
  engines: string[];
  version: string;
}

/** GET /api/engines — static catalog facts plus two live probes. */
export interface EngineInfo {
  engine_id: string;
  uses_gpu: boolean;
  requires_validation: boolean;
  paid: boolean;
  supports_cloning: boolean;
  weights_cached: boolean | null; // best-effort cache probe; null for cloud engines / unknowable
  resident: boolean;
}

export interface EnginesOut {
  engines: EngineInfo[];
}

/** Slim view of GET /api/settings (redacted config) — only what screens consume. */
export interface SettingsOut {
  kokoro_default_voice: string; // the preset a full cast reset narrates with
  attribution_provider: string;
  // the LOCAL speaker-finding model (the one the system probe's ollama.model_installed checks),
  // even when the default reader is Claude
  attribution_model: string;
}

/** "ch013_b0042" -> 13; null when unparsable. */
export function chapterOfBlock(blockId: string | null): number | null {
  const m = blockId?.match(/^ch(\d+)_/);
  return m ? Number(m[1]) : null;
}

/** The six pipeline stages in signal-path order, with the card flag for each and its plain
    label (import = ingest, speakers = attribute, voices = assign, record = render, mp3s =
    assemble, audiobook = master). The flags are the server's; only the words are the UI's. */
export const STAGES = [
  ["ingested", "import"],
  ["attributed", "speakers"],
  ["assigned", "voices"],
  ["rendered", "record"],
  ["assembled", "mp3s"],
  ["mastered", "audiobook"],
] as const;

/** Which stage a running job kind lights up on the signal path. */
export const KIND_STAGE: Partial<Record<JobKind, (typeof STAGES)[number][0]>> = {
  attribute: "attributed",
  render: "rendered",
  assemble: "assembled",
  master: "mastered",
};
