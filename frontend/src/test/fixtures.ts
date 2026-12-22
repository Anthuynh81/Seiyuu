import type { BookCard, DesignOut, DesignTakeOut, EngineInfo, JobOut, SystemProbeOut, VoiceOut } from "../api/types";

/** Typed factories for the shapes most tests share. Only the widely-reused ones live here —
    screen-specific payloads belong next to the screen's test, built from api/types. */

export function makeBook(overrides: Partial<BookCard> = {}): BookCard {
  return {
    book_id: "demo",
    title: "Demo Book",
    authors: ["A. Author"],
    ingested: true,
    attributed: false,
    assigned: false,
    rendered: false,
    assembled: false,
    mastered: false,
    active_job: null,
    ...overrides,
  };
}

export function makeJob(overrides: Partial<JobOut> = {}): JobOut {
  return {
    job_id: "job-1",
    book_id: "demo",
    kind: "render",
    state: "running",
    progress_text: "chapter 1/3",
    error: null,
    cancel_requested: false,
    created_at: "2026-07-11T00:00:00Z",
    started_at: "2026-07-11T00:00:01Z",
    finished_at: null,
    is_terminal: false,
    params: null,
    ...overrides,
  };
}

/** GET /api/system?probe=true with everything healthy; override the parts a test breaks. */
export function makeSystemProbe(overrides: Partial<SystemProbeOut> = {}): SystemProbeOut {
  return {
    attribution: {
      provider: "local",
      model: "qwen2.5:7b",
      anthropic_model: "claude-test",
      prompt_version: "v6",
      hybrid: false,
    },
    keys: { anthropic_configured: false, elevenlabs_configured: false },
    apply_emotion: false,
    gpu_resident: null,
    active_job: null,
    queued_jobs: 0,
    audition_in_flight: false,
    ffmpeg_available: true,
    ollama: { base_url: "http://localhost:11434", reachable: true, model_installed: true },
    engines: ["kokoro", "chatterbox"],
    version: "0.9.0",
    ...overrides,
  };
}

export function makeEngine(overrides: Partial<EngineInfo> = {}): EngineInfo {
  return {
    engine_id: "kokoro",
    uses_gpu: true,
    requires_validation: false,
    paid: false,
    supports_cloning: false,
    weights_cached: true,
    resident: false,
    ...overrides,
  };
}

export function makeTake(take: number, overrides: Partial<DesignTakeOut> = {}): DesignTakeOut {
  return {
    take,
    seconds: 8,
    wpm: 175,
    in_pace: true,
    ok: true,
    score: 0.98,
    reason: null,
    audio_url: `/api/designs/0123456789ab/takes/${take}.wav`,
    kept_voice_id: null,
    ...overrides,
  };
}

/** A described voice whose three takes are made and none kept. */
export function makeDesign(overrides: Partial<DesignOut> = {}): DesignOut {
  return {
    design_id: "0123456789ab",
    name: "Old janitor",
    description: "A gruff man in his sixties",
    text: "I didn't expect to find anyone here.",
    takes_requested: 3,
    takes: [makeTake(1), makeTake(2), makeTake(3)],
    recommended: 2,
    created_at: "2026-12-21T10:00:00Z",
    for_character: null,
    live_job_id: null,
    incomplete: false,
    ...overrides,
  };
}

export function makeVoice(overrides: Partial<VoiceOut> = {}): VoiceOut {
  return {
    voice_id: "v1",
    name: "Narrator",
    kind: "cloned",
    engine: "breeze",
    preset_id: null,
    blend: null,
    reference_audio: "reference.wav",
    seed: 1234,
    consent_attested: true,
    consent: null,
    tags: [],
    created_at: "2026-12-21T10:00:00Z",
    has_audition: false,
    ...overrides,
  };
}
