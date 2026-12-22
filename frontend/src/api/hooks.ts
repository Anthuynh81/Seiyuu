import { type QueryClient, useMutation, useQueries, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo } from "react";

import { api, ApiError, postForm, postFormWithStatus, postJson } from "./client";
import type {
  ArchivedRenderMode,
  AssignmentDraftResponse,
  AssignmentWrite,
  AttributionOut,
  AuditionOut,
  CastAccent,
  CastStrategy,
  CastDesignedOut,
  CastPlan,
  DeliveryUpdate,
  CloneDraftOut,
  ClonedVoiceOut,
  DesignCreate,
  DesignOut,
  DesignsOut,
  DesignStartedOut,
  RowUpdate,
  BookDeletedOut,
  BookDetail,
  BooksOut,
  ChapterWordsOut,
  CharactersOverview,
  CloudSlotsOut,
  CostEstimateOut,
  CoverOut,
  EditLog,
  EditRequest,
  EnginesOut,
  EngineVoicesOut,
  IngestResponse,
  IngestResult,
  JobOut,
  JobsOut,
  LexiconEntry,
  LexiconOut,
  LexiconPreviewOut,
  LexiconSaved,
  QuoteResponse,
  LinkSuggestionsOut,
  RenderMode,
  RespellSuggestOut,
  RenderRequest,
  RenderSummaryOut,
  SaveCastOut,
  SegmentBrowserOut,
  SegmentWords,
  Series,
  SeriesListOut,
  SuggestCastResponse,
  SettingsOut,
  SystemProbeOut,
  SystemStatusOut,
  ValidationReportOut,
  VoiceAssignment,
  VoiceCreate,
  VoiceListOut,
  VoiceEngineOut,
  VoiceOut,
  VoiceReferencesOut,
} from "./types";
import { singleParams, type SingleSpec } from "../lib/render";

/** Polling discipline: this is THE live poll — book payloads deliberately carry no
    progress, so everything watching a job watches this one query. */
export function useLiveJobs() {
  return useQuery({
    queryKey: ["jobs", "live"],
    queryFn: () => api<JobsOut>("/api/jobs?state=queued&state=running"),
    refetchInterval: 2000,
    // keep polling in hidden tabs: JobCompletionWatcher and the finish chain both clock
    // off this poll, and "keep this page open" must not secretly mean "and visible"
    refetchIntervalInBackground: true,
  });
}

export function useBooks({ enabled = true }: { enabled?: boolean } = {}) {
  // Stable key: JobCompletionWatcher invalidates on job transitions, and a same-key
  // refetch keeps old data on screen — no undefined window, no derived-bookId flicker.
  // `enabled` only gates THIS observer's fetch (the nav rail needs the shelf only when it
  // has a book to check); the key and any cached data are shared with every other caller.
  return useQuery({
    queryKey: ["books"],
    queryFn: () => api<BooksOut>("/api/books"),
    enabled,
  });
}

/** The last few jobs across every subject, finished or not: what the finish notices read.
    No polling of its own — JobCompletionWatcher fetches it when a live job leaves the poll
    (and any ["jobs"] invalidation after a mutation refreshes it too). */
export const recentJobsQuery = {
  queryKey: ["jobs", "recent"] as const,
  queryFn: () => api<JobsOut>("/api/jobs?limit=10"),
};

export function useRecentJobs() {
  return useQuery(recentJobsQuery);
}

/** Jobs this session SAW leave the live poll, each fetched by id (GET /api/jobs/{id}). The
    recent window alone can miss them: the worker runs oldest-first, so a finishing job is
    usually the oldest live one and can sit below the 10 newest when work is queued behind it.
    Written only by JobCompletionWatcher (fetchDepartedJobs); the queryFn just re-reads the
    cache, so a broad ["jobs"] invalidation can't blank it. */
export const departedJobsKey = ["jobs", "departed"] as const;
const DEPARTED_KEEP = 50;

export function useDepartedJobs() {
  const qc = useQueryClient();
  return useQuery({
    queryKey: departedJobsKey,
    queryFn: () => qc.getQueryData<JobOut[]>(departedJobsKey) ?? [],
    staleTime: Infinity,
  });
}

export async function fetchDepartedJobs(qc: QueryClient, ids: string[]): Promise<void> {
  if (ids.length === 0) return;
  const rows = await Promise.all(
    // a 404 means the job went with its deleted book: nothing to tell
    ids.map((id) => api<JobOut>(`/api/jobs/${encodeURIComponent(id)}`).catch(() => null)),
  );
  const got = rows.filter((j): j is JobOut => j !== null && j.is_terminal);
  if (got.length === 0) return;
  const fresh = new Set(got.map((j) => j.job_id));
  qc.setQueryData<JobOut[]>(departedJobsKey, (prev) =>
    [...(prev ?? []).filter((j) => !fresh.has(j.job_id)), ...got].slice(-DEPARTED_KEEP),
  );
}

/** One job followed by id until it finishes (GET /api/jobs/{id}), polling only while it is
    live: for a recourse a row started itself and wants to see through (a voice sample's
    "Download now"). null = nothing to follow. A new key under ["jobs"], so any ["jobs"]
    invalidation refreshes it too. */
export function useJob(jobId: string | null) {
  return useQuery({
    queryKey: ["jobs", "one", jobId],
    queryFn: () => api<JobOut>(`/api/jobs/${encodeURIComponent(jobId ?? "")}`),
    enabled: jobId !== null,
    refetchInterval: (q) => (q.state.data?.is_terminal ? false : 2000),
  });
}

/** A wider job window for the Library shelf: each card's latest unresolved failure. A
    failure inside this window always has every NEWER job inside it too, so "superseded by a
    newer job of the same kind" is decided on complete data. Refreshed by
    JobCompletionWatcher when a job finishes; no polling. */
export function useShelfJobs() {
  return useQuery({
    queryKey: ["jobs", "shelf"],
    queryFn: () => api<JobsOut>("/api/jobs?limit=200"),
  });
}

export function useCancelJob() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (jobId: string) => api<JobOut>(`/api/jobs/${jobId}/cancel`, { method: "POST" }),
    onSettled: () => qc.invalidateQueries({ queryKey: ["jobs"] }),
  });
}

export function useIngest() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: async (file: File): Promise<IngestResult> => {
      const form = new FormData();
      form.append("file", file);
      const { data, status } = await postFormWithStatus<IngestResponse>("/api/books", form);
      // the route answers 200 (not 201) when these exact bytes were already ingested
      return { ...data, already_in_library: status === 200 };
    },
    onSuccess: () => qc.invalidateQueries({ queryKey: ["books"] }),
  });
}

/** Delete a whole book. `confirm_paid` gates the discard of paid cloud renders: the first
    call sends false; a 402 (payment_confirmation_required, detail = PaidArtifacts) lets the
    UI escalate by re-sending true. 409 (conflicting_job) and 500 (partial_delete) propagate
    to the caller as ApiError. */
export function useDeleteBook() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ bookId, confirmPaid }: { bookId: string; confirmPaid: boolean }) =>
      api<BookDeletedOut>(`/api/books/${encodeURIComponent(bookId)}?confirm_paid=${confirmPaid}`, {
        method: "DELETE",
      }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["books"] });
      qc.invalidateQueries({ queryKey: ["jobs"] });
    },
  });
}

// -- render & jobs ------------------------------------------------------------------------

export function useBook(bookId: string | null) {
  // Stable key (see useBooks): invalidation-driven freshness instead of key churn.
  return useQuery({
    queryKey: ["book", bookId],
    queryFn: ({ signal }) => api<BookDetail>(`/api/books/${bookId}`, { signal }),
    enabled: bookId !== null,
  });
}

export function useBookJobs(bookId: string | null) {
  return useQuery({
    queryKey: ["jobs", "book", bookId],
    queryFn: () => api<JobsOut>(`/api/jobs?book_id=${encodeURIComponent(bookId!)}&limit=25`),
    enabled: bookId !== null,
    refetchInterval: 2500,
    refetchIntervalInBackground: true, // the assemble->master finish chain advances on this poll
  });
}

function chapterParams(chapters: number[]): string {
  return chapters.map((c) => `&chapters=${c}`).join("");
}

export function useEstimate(
  bookId: string | null,
  mode: RenderMode,
  chapters: number[],
  ready: boolean,
  applyEmotion?: boolean, // F2b: undefined -> server default; must match what's minted/rendered
  force = false, // re-render: price cached in-scope segments as billable work (parity with render)
  single?: SingleSpec, // one narrator: the voice/speed priced; must match the quote and render
) {
  const emo = applyEmotion === undefined ? "" : `&apply_emotion=${applyEmotion}`;
  const frc = force ? "&force=true" : "";
  const one = mode === "single" ? singleParams(single) : "";
  return useQuery({
    queryKey: ["estimate", bookId, mode, chapters, applyEmotion ?? null, force, one],
    queryFn: () =>
      api<CostEstimateOut>(
        `/api/books/${bookId}/cost-estimate?mode=${mode}${chapterParams(chapters)}${emo}${frc}${one}`,
      ),
    enabled: bookId !== null && ready,
  });
}

/** Which chapters already have rendered audio (404 until the first render = none). */
export function useRenderSummary(bookId: string | null, rendered: boolean) {
  return useQuery({
    queryKey: ["render-summary", bookId, rendered],
    queryFn: () => api<RenderSummaryOut>(`/api/books/${bookId}/render`),
    enabled: bookId !== null && rendered,
  });
}

export function useValidation(bookId: string | null, rendered: boolean) {
  return useQuery({
    queryKey: ["validation", bookId],
    queryFn: () => api<ValidationReportOut>(`/api/books/${bookId}/validation`),
    enabled: bookId !== null && rendered,
  });
}

/** Point manifest.json — the render truth Listen/assemble/master read — at the chosen mode's
    archived render: an atomic pointer move on the server, no synthesis, no cache touch.
    Invalidates every reader of the active manifest: the render summary (Render & Jobs AND
    Listen's provenance/chapter list), the segment rows (has_audio/audio_key drive the
    read-along; word timings are content-addressed by audio_key so they follow the refetch),
    the validation report, and the book detail. A 409 conflicting_job (a render/assemble/
    master job owns the manifest right now) surfaces as ApiError for the control to render. */
export function useSwitchRenderMode(bookId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (mode: ArchivedRenderMode) =>
      postJson<RenderSummaryOut>(`/api/books/${bookId}/render/mode`, { mode }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["render-summary", bookId] });
      qc.invalidateQueries({ queryKey: ["segments", bookId] });
      qc.invalidateQueries({ queryKey: ["validation", bookId] });
      qc.invalidateQueries({ queryKey: ["book", bookId] });
    },
  });
}

export function useMintQuote(bookId: string) {
  return useMutation({
    mutationFn: ({
      mode,
      chapters,
      applyEmotion,
      force,
      single,
    }: {
      mode: RenderMode;
      chapters: number[];
      applyEmotion?: boolean; // F2b: bound into the quote fingerprint; must match the render
      force?: boolean; // re-render: quote must be minted force=True to authorize a forced render
      single?: SingleSpec; // one narrator: the same spec the estimate priced and the render sends
    }) =>
      postJson<QuoteResponse>(`/api/books/${bookId}/quotes`, {
        mode,
        chapters,
        ...(mode === "single" ? { single: single ?? {} } : {}),
        ...(applyEmotion === undefined ? {} : { apply_emotion: applyEmotion }),
        ...(force ? { force: true } : {}),
      }),
  });
}

export interface AttributeInput {
  chapters: number[]; // [] = whole book; a subset merges into the existing report
  provider?: "local" | "anthropic";
  model?: string;
  confirm_paid?: boolean; // anthropic runs are paid — the enqueue 402s without this
}

export function useAttribute(bookId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (input: AttributeInput) => postJson<JobOut>(`/api/books/${bookId}/attribute`, input),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["jobs"] });
      qc.invalidateQueries({ queryKey: ["book", bookId] });
    },
  });
}

// -- pronunciation lexicon -----------------------------------------------------------------

export function useLexicon(bookId: string | null) {
  return useQuery({
    queryKey: ["lexicon", bookId],
    queryFn: () => api<LexiconOut>(`/api/books/${bookId}/lexicon`),
    enabled: bookId !== null,
  });
}

/** Save the whole lexicon. Returns the affected-segment count vs the previous save so the UI
    can tell the user how many segments the change re-synthesizes. Editing invalidates the
    estimate (normalized_text_hash shifts) and the book (a lexicon is per-book input). */
export function useSaveLexicon(bookId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (entries: LexiconEntry[]) =>
      api<LexiconSaved>(`/api/books/${bookId}/lexicon`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ entries }),
      }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["lexicon", bookId] });
      qc.invalidateQueries({ queryKey: ["estimate", bookId] });
    },
  });
}

/** Affected-segment count for a PROPOSED lexicon, without saving — shown before commit. */
export function usePreviewLexicon(bookId: string) {
  return useMutation({
    mutationFn: (entries: LexiconEntry[]) =>
      postJson<LexiconPreviewOut>(`/api/books/${bookId}/lexicon/preview`, { entries }),
  });
}

export interface RespellInput {
  terms?: string[]; // omit/empty -> the backend uses the deterministic hard-name suggestions
  provider?: string; // override the configured provider ("local" free | "anthropic" PAID)
  confirm_paid?: boolean; // required when the resolved provider is anthropic (paid)
}

/** F3 (v1.1): opt-in LLM respelling suggestions for hard terms. ADVISORY — writes nothing; the
    user folds accepted respellings into the editor (see lib/applyRespellings) and saves. A 402
    means the resolved provider is anthropic and confirm_paid is required. */
export function useSuggestRespellings(bookId: string) {
  return useMutation({
    mutationFn: (input: RespellInput = {}) =>
      postJson<RespellSuggestOut>(`/api/books/${bookId}/lexicon/suggest-respellings`, input),
  });
}

export function useSystem() {
  return useQuery({
    queryKey: ["system"],
    queryFn: () => api<SystemStatusOut>("/api/system"),
    staleTime: 60_000, // config facts; no need to poll
  });
}

/** Live health: ?probe=true reaches out to Ollama (reachable + model pulled) and checks
    ffmpeg. NEW key ["system","probe"] — never folded into ["system"]'s config facts. Polls
    gently (30 s, visible tab only) and on focus, so starting a service and switching back
    to the browser updates the pill. */
export function useSystemProbe() {
  return useQuery({
    queryKey: ["system", "probe"],
    queryFn: () => api<SystemProbeOut>("/api/system?probe=true"),
    refetchOnWindowFocus: true,
    refetchInterval: 30_000,
  });
}

/** The engine catalog with each local engine's weights-cached probe. A warm-up job changes
    weights_cached/resident; JobCompletionWatcher invalidates ["engines"] when a job ends. */
export function useEngines() {
  return useQuery({
    queryKey: ["engines"],
    queryFn: () => api<EnginesOut>("/api/engines"),
  });
}

/** Redacted server config. Settings freeze at server start, so one fetch per session is
    plenty. Only mounted by screens that need it (the cast-reset dialog; the find-speakers
    panel when the default reader is Claude, for the local model's name). */
export function useSettings({ enabled = true }: { enabled?: boolean } = {}) {
  return useQuery({
    queryKey: ["settings"],
    queryFn: () => api<SettingsOut>("/api/settings"),
    staleTime: Infinity,
    enabled,
  });
}

// -- character review ----------------------------------------------------------------------

/** One fetcher for the ["characters", id] key, so every reader of it caches the same shape. */
function fetchCharacters(bookId: string): Promise<CharactersOverview> {
  return api<CharactersOverview>(`/api/books/${bookId}/characters?sample_lines=1`);
}

export function useCharacters(bookId: string | null, attributed: boolean) {
  return useQuery({
    queryKey: ["characters", bookId],
    queryFn: () => fetchCharacters(bookId as string),
    enabled: bookId !== null && attributed,
  });
}

/** Character names for several books at once (book id -> character id -> name), read through
    the same ["characters", id] key Character Review uses. A book whose characters can't be read
    simply has no entry; callers fall back to a generic label. */
export function useCharacterNames(bookIds: string[]): Map<string, Map<string, string>> {
  return useQueries({
    queries: bookIds.map((id) => ({
      queryKey: ["characters", id],
      queryFn: () => fetchCharacters(id),
      retry: false,
    })),
    combine: (results) => {
      const out = new Map<string, Map<string, string>>();
      results.forEach((r) => {
        if (r.data) out.set(r.data.book_id, new Map(r.data.characters.map((c) => [c.id, c.name])));
      });
      return out;
    },
  });
}

/** The segment browser's server-side view filters (`?speaker=` / `?low_confidence=`). */
export interface SegmentFilter {
  /** a character id, or "narration" */
  speaker?: string | null;
  lowConfidence?: boolean;
}

/** One chapter's segment rows. The unfiltered view keeps its ["segments", book, chapter] key;
    a filtered view adds its query string as a 4th part, so every invalidation of a book's (or
    a chapter's) segments refreshes the filtered views too. */
export function segmentsQuery(bookId: string | null, chapter: number, filter?: SegmentFilter) {
  const qs = new URLSearchParams();
  if (filter?.speaker) qs.set("speaker", filter.speaker);
  if (filter?.lowConfidence) qs.set("low_confidence", "true");
  const search = qs.toString();
  return {
    queryKey: search ? ["segments", bookId, chapter, search] : ["segments", bookId, chapter],
    // signal: rapid chapter paging aborts the superseded fetch instead of letting the
    // server finish a whole-chapter payload nobody will read
    queryFn: ({ signal }: { signal?: AbortSignal }) =>
      api<SegmentBrowserOut>(
        `/api/books/${bookId}/chapters/${chapter}/segments${search ? `?${search}` : ""}`,
        { signal },
      ),
  };
}

export function useSegments(
  bookId: string | null,
  chapter: number,
  attributed: boolean,
  filter?: SegmentFilter,
) {
  return useQuery({
    ...segmentsQuery(bookId, chapter, filter),
    enabled: bookId !== null && attributed,
  });
}

/** The chapter's effective attribution report, trimmed to one chapter (`?chapters=`), for the
    per-segment emotion side-channel the Review screen shows (Phase 1 F2). Read-only: emotion is
    captured by v5/v6 attribution regardless of the server's opt-in `apply_emotion` render flag.
    Keyed under "attribution" so a recorded edit (invalidateReview) also refreshes it. */
export function useChapterAttribution(bookId: string | null, chapter: number, attributed: boolean) {
  return useQuery({
    queryKey: ["attribution", bookId, chapter],
    queryFn: ({ signal }) =>
      api<AttributionOut>(`/api/books/${bookId}/attribution?chapters=${chapter}`, { signal }),
    enabled: bookId !== null && attributed,
  });
}

/** One clip = one rendered wav we want whisper word-timings for. `audioKey` is the wav's
    SegmentKey hash: it changes iff the audio content changes, so it doubles as the
    react-query cache key AND the cache-buster (a re-render re-fetches, never serves stale). */
export interface SegmentWordsClip {
  key: string; // `${block_id}:${audio_segment}` — matches the player clip key
  blockId: string;
  segment: number;
  audioKey: string | null;
}

export interface SegmentWordsResult {
  /** Only clips whose words resolved (200) land here; a 404 or still-loading clip is absent,
      and the read-along keeps its length-interpolated fallback for it. */
  byKey: Map<string, SegmentWords>;
  /** Stable signature of which clips have resolved — cheap dependency for the apply effect. */
  sig: string;
}

/** Signature of which clips have resolved AND at what audio identity. Folding `audioKey` in
    means a re-render / reassignment that swaps a clip's wav (same clip key, new audio_key)
    flips the signature even when the SET of resolved keys is unchanged — so the read-along
    re-applies the fresh whisper timings instead of silently keeping the old ones. Pure and
    order-independent (sorted). */
export function resolvedSig(resolved: { key: string; audioKey: string | null }[]): string {
  return resolved
    .map((r) => `${r.key}@${r.audioKey ?? ""}`)
    .sort()
    .join("|");
}

/** Fetch whisper word-timings for every clip in a chapter in ONE batch request (one
    manifest parse server-side, instead of an HTTP request — and a manifest parse — per
    wav). Clips the server omitted (missing wav / failed alignment) or a 404 for the whole
    chapter (not yet rendered) simply stay on interpolation. The key folds every clip's
    audio_key, so a re-render (new audio identity) refetches; content-addressed, so
    staleTime is infinite. */
export function useSegmentWords(
  bookId: string | null,
  chapter: number,
  clips: SegmentWordsClip[],
): SegmentWordsResult {
  const clipsSig = resolvedSig(clips);
  const q = useQuery({
    queryKey: ["segment-words", bookId, chapter, clipsSig],
    queryFn: async ({ signal }): Promise<ChapterWordsOut | null> => {
      try {
        return await api<ChapterWordsOut>(`/api/books/${bookId}/chapters/${chapter}/words`, {
          signal,
        });
      } catch (e) {
        if (e instanceof ApiError && e.status === 404) return null; // not rendered — interpolate
        throw e;
      }
    },
    enabled: bookId !== null && clips.length > 0,
    staleTime: Infinity,
  });
  return useMemo(() => {
    const byKey = new Map<string, SegmentWords>();
    const resolved: { key: string; audioKey: string | null }[] = [];
    for (const c of clips) {
      const w = q.data?.words[c.key];
      if (w) {
        byKey.set(c.key, w);
        resolved.push({ key: c.key, audioKey: c.audioKey });
      }
    }
    return { byKey, sig: resolvedSig(resolved) };
  }, [q.data, clips]);
}

export function useEditLog(bookId: string | null) {
  return useQuery({
    queryKey: ["edits", bookId],
    queryFn: () => api<EditLog>(`/api/books/${bookId}/edits`),
    enabled: bookId !== null,
  });
}

function invalidateReview(qc: ReturnType<typeof useQueryClient>, bookId: string) {
  for (const key of ["characters", "segments", "attribution", "edits", "estimate"] as const) {
    qc.invalidateQueries({ queryKey: [key, bookId] });
  }
}

export function useRecordEdit(bookId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (edit: EditRequest) => postJson<Record<string, unknown>>(`/api/books/${bookId}/edits`, edit),
    onSuccess: () => invalidateReview(qc, bookId),
  });
}

export function useUndoEdit(bookId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => api<{ removed: Record<string, unknown> }>(`/api/books/${bookId}/edits/last`, { method: "DELETE" }),
    onSuccess: () => invalidateReview(qc, bookId),
  });
}

export function useStartJob(bookId: string, path: "render" | "assemble" | "master") {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: RenderRequest | Record<string, never>) =>
      postJson<JobOut>(`/api/books/${bookId}/${path}`, body),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["jobs"] }),
  });
}

/** Cover art for the .m4b master (and the Listen shelf). PUT multipart replaces; DELETE is
    idempotent. Both invalidate the book detail so `cover` refreshes everywhere — but the
    GET /cover URL itself never changes, so the caller must cache-bust its preview (the
    audio_key ?v= trick). 415/413/409 surface as ApiError for the control to render. */
export function useUploadCover(bookId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (file: File) => {
      const form = new FormData();
      form.append("file", file);
      return api<CoverOut>(`/api/books/${bookId}/cover`, { method: "PUT", body: form });
    },
    onSuccess: () => qc.invalidateQueries({ queryKey: ["book", bookId] }),
  });
}

export function useDeleteCover(bookId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => api<void>(`/api/books/${bookId}/cover`, { method: "DELETE" }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["book", bookId] }),
  });
}

// -- casting (voice assignment) --------------------------------------------------------------

export function useAssignment(bookId: string | null, attributed: boolean) {
  return useQuery({
    queryKey: ["assignment", bookId],
    queryFn: async () => {
      try {
        return await api<VoiceAssignment>(`/api/books/${bookId}/assignment`);
      } catch (e) {
        if (e instanceof ApiError && e.status === 404) return null; // not cast yet
        throw e;
      }
    },
    enabled: bookId !== null && attributed,
  });
}

function invalidateCasting(qc: ReturnType<typeof useQueryClient>, bookId: string) {
  qc.invalidateQueries({ queryKey: ["assignment", bookId] });
  qc.invalidateQueries({ queryKey: ["castPlan", bookId] }); // a hand pick is marked "keep" there
  qc.invalidateQueries({ queryKey: ["voices"] }); // draft creates auto-blend voices
  qc.invalidateQueries({ queryKey: ["books"] }); // the assigned stage flag flips
  qc.invalidateQueries({ queryKey: ["book", bookId] });
  qc.invalidateQueries({ queryKey: ["estimate", bookId] }); // assignment hash drifts quotes
  // A cast change makes any existing render stale: refresh the summary so its
  // rendered_assignment_hash is re-read and the "re-render to hear it" banner surfaces.
  qc.invalidateQueries({ queryKey: ["render-summary", bookId] });
}

/** The inputs a smart-cast PREVIEW is computed from — and that its apply must repeat, so the
    applied cast is the one the user saw. Omitted narrator = the server keeps the saved one
    (keep_existing) or uses the default; `accent` steers the voices the caster makes; `overrides`
    are character_id -> voice_id picks from the preview table (they win over the caster and over
    saved picks). `stage` is sent so a preview/apply never silently demotes a "final" cast. */
export interface SuggestInput {
  narrator_voice_id?: string;
  accent?: CastAccent;
  overrides?: Record<string, string>;
  stage?: "draft" | "final";
}

export interface DraftInput extends SuggestInput {
  strategy?: CastStrategy; // "hash" (legacy) | "smart" (collision-free book cast)
  recast?: boolean; // smart only: overwrite existing auto voices (re-renders them)
  // (overrides, from SuggestInput) F5: character_id -> voice_id inherited from a series or picked
  // in the preview; wins over the auto-cast pick. The smart caster reserves these so a new
  // character is never cast onto a pinned voice.
  // F4 (v1.1): smart only. Run the opt-in Layer-2 LLM caster for per-character voice-trait
  // preferences that bias the tie-breaker. cast_book still enforces distinctness/determinism, so
  // this can only change WHICH distinct voice a character takes. A 402 means the resolved cast
  // provider is anthropic and confirm_paid is required.
  use_llm?: boolean;
  cast_provider?: string; // override the configured cast provider ("local" | "anthropic")
  confirm_paid?: boolean; // required when the resolved cast provider is anthropic (paid)
  // Omitted/true (the server default): KEEP the saved narrator, thought voice and every manual
  // pick (a voice that is not "<char_id>_auto") — a re-draft only fills newly-discovered
  // characters. false is a full reset that discards them; the UI gates it behind a confirm.
  keep_existing?: boolean;
}

export function useDraftAssignment(bookId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (input: DraftInput = {}) =>
      postJson<AssignmentDraftResponse>(`/api/books/${bookId}/assignment/draft`, input),
    onSuccess: () => invalidateCasting(qc, bookId),
  });
}

/** PREVIEW the smart cast without writing anything — returns the proposed distinct-voice
    assignment plus which auto voices it would create vs (with recast) overwrite. Apply it by
    calling useDraftAssignment with strategy:"smart". */
export function useSuggestCast(bookId: string) {
  return useMutation({
    mutationFn: (input: SuggestInput = {}) =>
      postJson<SuggestCastResponse>(`/api/books/${bookId}/assignment/suggest`, { strategy: "smart", ...input }),
  });
}

export function useSaveAssignment(bookId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: AssignmentWrite) =>
      api<VoiceAssignment>(`/api/books/${bookId}/assignment`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      }),
    onSuccess: (saved) => {
      // now, not after the refetch: until then the screen would still count as unsaved
      qc.setQueryData(["assignment", bookId], saved);
      invalidateCasting(qc, bookId);
    },
  });
}

/** Cast ONE character (NARRATOR_ROW = the narrator) in the book's saved cast; nobody else
    changes. The book travels with the call, never with the screen: the window that made the
    voice may still be open after the page behind it moved to another book. */
export function useCastVoice() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (input: { bookId: string; characterId: string; voiceId: string }) =>
      postJson<VoiceAssignment>(`/api/books/${encodeURIComponent(input.bookId)}/assignment/cast`, {
        character_id: input.characterId,
        voice_id: input.voiceId,
      }),
    onSuccess: (saved, { bookId }) => {
      qc.setQueryData(["assignment", bookId], saved);
      invalidateCasting(qc, bookId);
    },
  });
}

// -- series / library voice consistency (F5) -------------------------------------------------

/** All declared series (global registry). */
export function useSeriesList() {
  return useQuery({ queryKey: ["series"], queryFn: () => api<SeriesListOut>("/api/series") });
}

/** Create a series SEEDED from a book — its cast becomes the initial voice_links. The book must
    be attributed and assigned (the backend 409s / 4xx otherwise, surfaced to the caller). */
export function useCreateSeries() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ name, bookId }: { name: string; bookId: string }) =>
      postJson<Series>("/api/series", { name, book_id: bookId }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["series"] }),
  });
}

/** Attach a sibling book to a series (idempotent). Does NOT learn its cast — that is the
    explicit save-cast action, so precision is preserved. */
export function useAddBookToSeries(seriesId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (bookId: string) =>
      postJson<Series>(`/api/series/${seriesId}/books`, { book_id: bookId }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["series"] }),
  });
}

/** Cross-book link SUGGESTIONS for a book joining a series: each character whose name matches an
    existing link, for the user to confirm. Never auto-applied. Scoped to this series only. */
export function useLinkSuggestions(seriesId: string | null, bookId: string | null, enabled: boolean) {
  return useQuery({
    queryKey: ["link-suggestions", seriesId, bookId],
    queryFn: () =>
      api<LinkSuggestionsOut>(`/api/series/${seriesId}/books/${bookId}/link-suggestions`),
    enabled: enabled && seriesId !== null && bookId !== null,
  });
}

/** Explicit write-back: fold a book's cast into the series' voice_links (last-write-wins). The
    only path that grows a series' links from a book — nothing is learned silently. */
export function useSaveCastToSeries(seriesId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (bookId: string) =>
      postJson<SaveCastOut>(`/api/series/${seriesId}/save-cast`, { book_id: bookId }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["series"] }),
  });
}

/** Remove a character's voice link by identity key (case-insensitive; idempotent). */
export function useUnlinkSeries(seriesId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (name: string) =>
      api<Series>(`/api/series/${seriesId}/links?name=${encodeURIComponent(name)}`, {
        method: "DELETE",
      }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["series"] }),
  });
}

// -- voice studio --------------------------------------------------------------------------

export function useVoices({ enabled = true }: { enabled?: boolean } = {}) {
  return useQuery({ queryKey: ["voices"], queryFn: () => api<VoiceListOut>("/api/voices"), enabled });
}

export function useCloudSlots() {
  return useQuery({ queryKey: ["cloud-slots"], queryFn: () => api<CloudSlotsOut>("/api/cloud-slots") });
}

export function useKokoroPresets({ enabled = true }: { enabled?: boolean } = {}) {
  return useQuery({
    queryKey: ["engine-voices", "kokoro"],
    queryFn: () => api<EngineVoicesOut>("/api/engines/kokoro/voices"),
    enabled,
    staleTime: Infinity, // hardcoded preset catalog
  });
}

export function useCreateVoice() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (body: VoiceCreate) => postJson<VoiceOut>("/api/voices", body),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["voices"] }),
  });
}

/** Clone a clip into a draft: a voice that can be heard but is not in the library yet. */
export function useCreateCloneDraft() {
  return useMutation({
    mutationFn: (input: { file: File; name: string; attestedBy: string; transcript?: string }) => {
      const form = new FormData();
      form.append("file", input.file);
      form.append("name", input.name);
      form.append("consent", "true");
      form.append("attested_by", input.attestedBy);
      if (input.transcript?.trim()) form.append("transcript", input.transcript.trim());
      return postForm<CloneDraftOut>("/api/voices/clone/drafts", form);
    },
  });
}

/** A voice just saved: list it now, from the reply. It is cast at once, and the refetch can take
    seconds on a busy server: until then its row would read as having no voice. */
function addVoice(qc: QueryClient, voice: VoiceOut) {
  qc.setQueryData<VoiceListOut>(
    ["voices"],
    (cur) => cur && { ...cur, voices: [...cur.voices.filter((v) => v.voice_id !== voice.voice_id), voice] },
  );
  void qc.invalidateQueries({ queryKey: ["voices"] });
}

/** Save a draft as a library voice, with the sample already heard. The draft is gone after. */
export function useSaveCloneDraft() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ draftId, name }: { draftId: string; name: string }) =>
      postJson<ClonedVoiceOut>(`${cloneDraftUrl(draftId)}/save`, { name }),
    onSuccess: (voice) => addVoice(qc, voice),
  });
}

export const cloneDraftUrl = (draftId: string) => `/api/voices/clone/drafts/${encodeURIComponent(draftId)}`;

/** Fire and forget: nobody is left to tell, and the server purges old drafts anyway.
    `keepalive` lets it finish when the page is going away. */
export function discardCloneDraft(draftId: string): void {
  api<void>(cloneDraftUrl(draftId), { method: "DELETE", keepalive: true }).catch(() => {});
}

/** The book's cast plan (Qwen-first casting); null until it has been described. Refreshed by
    JobCompletionWatcher when a describe/design-cast job finishes (key "castPlan"). */
export function useCastPlan(bookId: string | null) {
  return useQuery({
    queryKey: ["castPlan", bookId],
    queryFn: async () => {
      try {
        return await api<CastPlan>(`/api/books/${bookId}/cast-plan`);
      } catch (e) {
        if (e instanceof ApiError && e.status === 404) return null;
        throw e;
      }
    },
    enabled: bookId !== null,
  });
}

/** Queue the describer job (the local LLM drafts every character's voice description). */
export function useDescribeCast(bookId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => postJson<JobOut>(`/api/books/${bookId}/cast-plan/describe`, {}),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["jobs"] }),
  });
}

/** Every save of a book's cast plan replies with the whole plan, which replaces the cached
    one. Saves therefore run one at a time per book (a mutation scope): two replies landing out
    of order would leave the older snapshot on screen. */
const planScope = (bookId: string) => ({ id: `castPlan-${bookId}` });

/** Save Review-table edits; the server's plan replaces the cached one. */
export function useUpdateCastPlan(bookId: string) {
  const qc = useQueryClient();
  return useMutation({
    scope: planScope(bookId),
    mutationFn: (updates: RowUpdate[]) =>
      api<CastPlan>(`/api/books/${bookId}/cast-plan`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ updates }),
      }),
    onSuccess: (plan) => qc.setQueryData(["castPlan", bookId], plan),
  });
}

/** Save the book's delivery direction (same PUT as the row edits). The instruction is part of
    a Breeze line's cache key, so the estimate's "already recorded" counts move: refresh it. */
export function useUpdateDelivery(bookId: string) {
  const qc = useQueryClient();
  return useMutation({
    scope: planScope(bookId),
    mutationFn: (delivery: DeliveryUpdate) =>
      api<CastPlan>(`/api/books/${bookId}/cast-plan`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ delivery }),
      }),
    onSuccess: (plan) => {
      qc.setQueryData(["castPlan", bookId], plan);
      qc.invalidateQueries({ queryKey: ["estimate", bookId] });
    },
  });
}

/** Queue the design-cast job (a voice per row, then the book's assignment). */
export function useDesignCast(bookId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: () => postJson<JobOut>(`/api/books/${bookId}/cast-plan/design`, {}),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["jobs"] }),
  });
}

/** Swap a designed row to another of its takes; re-points everyone sharing that voice. */
export function useCastTake(bookId: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (input: { characterId: string; take: number }) =>
      postJson<CastDesignedOut>(
        `/api/books/${bookId}/cast-plan/rows/${encodeURIComponent(input.characterId)}/take`,
        { take: input.take },
      ),
    onSuccess: (out) => {
      qc.setQueryData(["castPlan", bookId], out.plan);
      qc.invalidateQueries({ queryKey: ["assignment"] });
      qc.invalidateQueries({ queryKey: ["voices"] });
      qc.invalidateQueries({ queryKey: ["designs"] });
    },
  });
}

/** One design's detail; under its own word so no id can collide with ["designs","unfinished"]. */
const designKey = (designId: string | null) => ["designs", "one", designId] as const;

/** A design whose job was just queued: show it as being made at once, and refresh the list. */
function designQueued(qc: QueryClient, out: DesignStartedOut) {
  qc.invalidateQueries({ queryKey: ["designs"] });
  qc.setQueryData<DesignOut>(designKey(out.design.design_id), { ...out.design, live_job_id: out.job.job_id });
  qc.setQueryData(["jobs", "one", out.job.job_id], out.job);
  qc.invalidateQueries({ queryKey: ["jobs", "live"] });
}

/** Start a voice design: a `design` job makes the takes (GET /api/designs/{id} shows them). */
export function useStartDesign() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (input: DesignCreate) => postJson<DesignStartedOut>("/api/designs", input),
    onSuccess: (out) => designQueued(qc, out),
  });
}

/** Make the takes a stopped or failed design is missing. */
export function useResumeDesign() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (designId: string) =>
      postJson<DesignStartedOut>(`/api/designs/${encodeURIComponent(designId)}/resume`, {}),
    onSuccess: (out) => designQueued(qc, out),
    // refused: another tab queued it, or nothing is missing any more
    onError: () => qc.invalidateQueries({ queryKey: ["designs"] }),
  });
}

/** Voices the user started describing and hasn't picked a take for, newest first. Refreshed by
    JobCompletionWatcher when a design job ends, and by start / resume / keep / discard. */
export function useUnfinishedDesigns() {
  return useQuery({
    queryKey: ["designs", "unfinished"],
    queryFn: () => api<DesignsOut>("/api/designs"),
  });
}

export function useDiscardDesign() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (designId: string) =>
      api<void>(`/api/designs/${encodeURIComponent(designId)}`, { method: "DELETE" }),
    onSettled: (_out, error, designId) => {
      // its takes are gone (or already were): a link to it must not show the ones read before
      if (!error || (error instanceof ApiError && error.code === "not_found")) {
        qc.removeQueries({ queryKey: designKey(designId) });
      }
      return qc.invalidateQueries({ queryKey: ["designs", "unfinished"] });
    },
  });
}

/** One design's takes so far; polls while its job is live (takes land one by one). */
export function useDesign(designId: string | null, live: boolean) {
  return useQuery({
    queryKey: designKey(designId),
    queryFn: () => api<DesignOut>(`/api/designs/${encodeURIComponent(designId ?? "")}`),
    enabled: designId !== null,
    refetchInterval: live ? 2000 : false,
  });
}

/** Keep one take as a library voice (a clone of it). */
export function useKeepDesignTake() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ designId, ...body }: { designId: string; take: number; name?: string }) =>
      postJson<VoiceOut>(`/api/designs/${encodeURIComponent(designId)}/keep`, body),
    onSuccess: (voice, { designId, take }) => {
      addVoice(qc, voice);
      // now, not after the refetch: until then the take could be kept a second time
      qc.setQueryData<DesignOut>(
        designKey(designId),
        (d) => d && { ...d, takes: d.takes.map((t) => (t.take === take ? { ...t, kept_voice_id: voice.voice_id } : t)) },
      );
      qc.invalidateQueries({ queryKey: ["designs"] });
    },
  });
}

/** Synthesize a voice sample. `text` (≤500 chars, the endpoint's limit — see
    lib/audition.ts auditionLine) is what it speaks, e.g. a character's own line; omitted, the
    server's default sentence plays. The mutation variable stays the explicit paid
    confirmation, so no retry can silently upgrade an unpaid attempt. `url` is where the sample
    is made: a library voice's audition, or an unsaved clone's sample. */
export function useAudition(url: string, text?: string) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (confirmPaid: boolean) =>
      postJson<AuditionOut>(url, {
        confirm_paid: confirmPaid,
        ...(text ? { text } : {}),
      }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["voices"] });
      qc.invalidateQueries({ queryKey: ["cloud-slots"] });
    },
  });
}

export function useSetVoiceTags() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ voiceId, tags }: { voiceId: string; tags: string[] }) =>
      api<VoiceOut>(`/api/voices/${voiceId}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tags }),
      }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["voices"] }),
  });
}

/** Rename a voice — a pure label change (PATCH name only). Characters reference voice_id and
    name is in no cache key, so no rendered audio drifts; recipe/seed stay immutable. */
export function useRenameVoice() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ voiceId, name }: { voiceId: string; name: string }) =>
      api<VoiceOut>(`/api/voices/${voiceId}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name }),
      }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["voices"] }),
  });
}

/** Move a cloned voice to another local cloning engine, in place. The voice id does not
    change, so no casting does; but every line it speaks gets a new cache key, so each book's
    estimate and render summary are refreshed (by key prefix: the switch names no book). */
export function useSwitchVoiceEngine() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ voiceId, engine }: { voiceId: string; engine: string }) =>
      postJson<VoiceEngineOut>(`/api/voices/${voiceId}/engine`, { engine }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["voices"] });
      qc.invalidateQueries({ queryKey: ["estimate"] });
      qc.invalidateQueries({ queryKey: ["render-summary"] });
    },
  });
}

/** Every book role still cast with a voice — what the delete confirmation shows. Its own key
    (never ["books"]/["book"]), always refetched when a dialog opens: it must be current. */
export function useVoiceReferences(voiceId: string | null) {
  const qc = useQueryClient();
  const q = useQuery({
    queryKey: ["voice-references", voiceId],
    queryFn: () => api<VoiceReferencesOut>(`/api/voices/${voiceId}/references`),
    enabled: voiceId !== null,
    staleTime: 0,
    refetchOnMount: "always",
    retry: false,
  });
  // a 404 means the voice is already gone (deleted elsewhere): refresh the library so its stale
  // card disappears, matching the dialog's "already deleted" message
  const gone = q.error instanceof ApiError && q.error.code === "not_found";
  useEffect(() => {
    if (gone) void qc.invalidateQueries({ queryKey: ["voices"] });
  }, [gone, qc]);
  return q;
}

/** Irreversible: the UI only calls this from the confirmation dialog. The references re-check
    right before DELETE is belt-and-braces (casting may change while the dialog is open); the
    server refuses a referenced voice too. */
export function useDeleteVoice() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: async (voiceId: string) => {
      const refs = await api<VoiceReferencesOut>(`/api/voices/${voiceId}/references`);
      if (refs.references.length > 0) {
        const roles = refs.references.map((r) => `${r.book_id} (${r.role})`).join(", ");
        throw new ApiError(409, "voice_referenced", `still assigned in: ${roles}`);
      }
      return api<{ deleted: string }>(`/api/voices/${voiceId}`, { method: "DELETE" });
    },
    onSuccess: () => qc.invalidateQueries({ queryKey: ["voices"] }),
    onError: (err, voiceId) => {
      // the dialog's list is out of date (voice_referenced) or the voice is already gone
      if (err instanceof ApiError && err.code === "voice_referenced") {
        return qc.invalidateQueries({ queryKey: ["voice-references", voiceId] });
      }
      if (err instanceof ApiError && err.code === "not_found") {
        return qc.invalidateQueries({ queryKey: ["voices"] });
      }
    },
  });
}

export function useWarmup() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (engineId: string) => api<JobOut>(`/api/engines/${engineId}/warmup`, { method: "POST" }),
    // RETURN the invalidation: the mutation stays pending until the live-jobs refetch has
    // landed, so a caller never sees "not pending, and no live job yet" (which would re-offer
    // the button for a round-trip and invite a duplicate_job click)
    onSuccess: () => qc.invalidateQueries({ queryKey: ["jobs"] }),
    // duplicate_job: one is already live (another tab, the CLI) — refetch so it shows as such
    onError: (err) => {
      if (err instanceof ApiError && err.code === "duplicate_job") {
        return qc.invalidateQueries({ queryKey: ["jobs", "live"] });
      }
    },
  });
}
