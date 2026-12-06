"""Single settings module: .env + defaults, paths resolved from the repo root."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# settings.py lives at src/seiyuu/settings.py; the project is always an
# editable install, so two parents up is the repo root.
REPO_ROOT = Path(__file__).resolve().parents[2]

# ElevenLabs API list price, USD per 1k characters, by model id (elevenlabs.io/pricing/api,
# verified 2026-10). These feed the paid-call cost gate and the render_max_usd ceiling, so
# an id NOT in this table is priced at the HIGHEST rate below — never under-estimate.
# Users on plan pricing set ELEVENLABS_PRICE_PER_1K_CHARS, which wins over the table.
ELEVENLABS_PRICE_PER_1K_CHARS: dict[str, float] = {
    "eleven_multilingual_v2": 0.08,
    "eleven_v3": 0.08,
    "eleven_turbo_v2_5": 0.04,
    "eleven_turbo_v2": 0.04,
    "eleven_flash_v2_5": 0.04,
    "eleven_flash_v2": 0.04,
}


def elevenlabs_price_per_1k_chars(model_id: str, override: float | None = None) -> float:
    """Effective USD/1k chars for ``model_id``: the explicit override when set, else the
    model's list rate, else (unknown model) the highest known rate. Always > 0 — paid-ness
    everywhere derives from cost_estimate(text) > 0."""
    if override is not None:
        if override <= 0:
            raise ValueError(f"elevenlabs price override must be > 0, got {override!r}")
        return override
    return ELEVENLABS_PRICE_PER_1K_CHARS.get(model_id, max(ELEVENLABS_PRICE_PER_1K_CHARS.values()))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Directories — always absolute, never cwd-relative.
    books_dir: Path = REPO_ROOT / "books"
    output_dir: Path = REPO_ROOT / "output"
    voices_dir: Path = REPO_ROOT / "voices"
    prompts_dir: Path = REPO_ROOT / "prompts"
    # Server-side operational state (M6: jobs.db) — global, not per-book artifacts.
    data_dir: Path = REPO_ROOT / "data"

    # Local attribution LLM (used from M2).
    ollama_base_url: str = "http://localhost:11434/v1"
    # Ollama transport: "native" (/api/chat — needed to disable thinking + set num_ctx,
    # required for reasoning models like Qwen3) or "openai" (the /v1 compat shim).
    ollama_transport: str = "native"
    # Context window for the native transport; the chunk's prompt + JSON output must fit.
    # gemma4:12b-it-qat at 8192 is ~8.0GB, fully on a 12GB GPU. On an 8GB card use
    # qwen2.5:7b (~4.7GB) or drop num_ctx — a model that spills to CPU is ~10x slower.
    ollama_num_ctx: int = 8192
    # Keep the model resident between chunks (a book is many calls seconds apart). The
    # explicit free-before-render unload is the M3 GPU resource manager's job; 0 here would
    # reload the model every chunk.
    ollama_keep_alive: str = "5m"
    attribution_provider: str = "local"
    # gemma4:12b-it-qat won the 2026-10-22 A/B on PDNC gold (design/attribution-model-ab-*):
    # 90.6% vs qwen2.5:7b's 70.6%, ~2.3x the time per chunk. qwen2.5:7b stays the fast /
    # 8GB fallback (ATTRIBUTION_MODEL=qwen2.5:7b in .env).
    attribution_model: str = "gemma4:12b-it-qat"
    # v5 (F1+F2): per-quote (hybrid) speaker attribution + per-segment emotion, the new base.
    # v6 = v5 + the thought-candidates section (selected when emit_thoughts is on). prompt_version
    # is part of the ChunkCacheKey, so bumping v3->v5 re-attributes every book onto v5/v6 while
    # old v3/v4 cached rows stay valid and never collide.
    attribution_prompt_version: str = "v5"
    # Emit Segment(type=thought) for interior monologue (its own voice at render). Opt-in,
    # default OFF: when off, attribution uses v5 (per-quote + emotion). When on, the run uses
    # the thought-aware v6 prompt (v5 + candidates) + candidate generation; because
    # prompt_version becomes "v6" the cache key differs from v5, so thought-on and thought-off
    # runs coexist without clobbering each other.
    emit_thoughts: bool = False
    # Smaller chunks keep a local model's JSON output well within num_ctx and make it far
    # more likely to honor the schema; overlap_blocks still gives cross-block context.
    attribution_chunk_tokens: int = 800
    attribution_chunk_overlap_blocks: int = 2
    attribution_max_local_retries: int = 2
    # Skip the LLM entirely for chunks with no quoted span / thought candidate — the model
    # provably cannot affect such a chunk's segments (see attribute_book). Off only if you
    # want CharacterMention enrichment from narration-only scenes.
    attribution_narration_fast_path: bool = True
    # Speaker calls below this confidence are surfaced for review in the characters report.
    attribution_confidence_threshold: float = 0.7
    # Hybrid escalation: when on, chunks that fail local retries re-run through anthropic.
    attribution_hybrid: bool = False

    # Opt-in LLM alias adjudication (fills the AliasResolver seam). Default OFF: the alias
    # post-pass stays deterministic-only and byte-identical, with no LLM call and no cost.
    # Runs only on a full-book attribute (a --chapter subset carries a partial registry) or
    # via the standalone `seiyuu adjudicate` command.
    attribution_adjudicate: bool = False
    # Adjudication provider: "local" (Ollama, free, reuses the warm GPU) or "anthropic"
    # (PAID; gated by the same missing-key ctor check as hybrid attribution).
    adjudication_provider: str = "local"
    # Adjudication model; defaults per-provider (attribution_model for local, anthropic_model
    # for anthropic) when left unset.
    adjudication_model: str | None = None
    adjudication_prompt_version: str = "v1"
    # Merge only when the adjudicator says same_person AND confidence >= this threshold;
    # otherwise the pair stays flagged for review rather than merged.
    adjudication_confidence_threshold: float = 0.85
    # Cap on candidate pairs sent to the LLM per run (bounds cost + prompt size); overflow is
    # flagged, not paid for. G1 (first-name) candidates are kept first.
    adjudication_candidate_cap: int = 40
    # Curated nickname/diminutive candidates (generator G3). Fuzzy/edit-distance matching is
    # intentionally not implemented (highest over-merge risk); this toggles only the table.
    adjudication_use_nicknames: bool = True

    # F3 opt-in LLM respell suggester (advisory enrichment over the deterministic hard-name
    # surfacer). Runs only on an explicit user action. "local" (Ollama, free) reuses the GPU
    # through the resource manager; "anthropic" is PAID and gated by confirm_paid + the key.
    # respell_model defaults per-provider (attribution_model for local, anthropic_model for
    # anthropic) when left unset.
    respell_provider: str = "local"
    respell_model: str | None = None
    respell_prompt_version: str = "v1"

    # F4 opt-in Layer-2 LLM caster (advisory voice-trait preference over the Phase-0 keyword
    # bias). Same explicit-action + paid-gate discipline as the respell suggester; cast_book
    # still enforces distinctness/determinism regardless of the LLM output.
    cast_provider: str = "local"
    cast_model: str | None = None
    cast_prompt_version: str = "v1"
    # Qwen-first casting (design/qwen-first-casting-2026-11-08.md): the LLM that drafts each
    # character's voice description. Local by default (free); anthropic is paid and gated like
    # the caster. describe_model defaults per provider, like cast_model.
    describe_provider: str = "local"
    describe_model: str | None = None
    describe_prompt_version: str = "v1"

    # TTS defaults (M1).
    tts_engine: str = "kokoro"
    kokoro_default_voice: str = "af_heart"

    # IndexTTS-2 (M7): a SECOND local cloning engine that CANNOT share this venv — it hard-pins
    # torch 2.8/cu128 + transformers 4.52, irreconcilable with chatterbox's torch 2.6 + transformers
    # 5. So it runs as a subprocess worker in its OWN cu128 uv env; this venv holds only the stdlib
    # adapter that drives it over newline-JSON stdio. These point at that separate env + weights.
    # Unset (None) until the engine is set up; the adapter fails loudly with an actionable message.
    indextts2_worker_python: Path | None = None  # python.exe of the cu128 IndexTTS-2 env
    indextts2_checkpoints_dir: Path | None = (
        None  # downloaded weights; model_version fingerprints it
    )
    indextts2_use_fp16: bool = True  # fp16 to fit the 8GB card (peak ~7.8GB — borderline)
    # First weights load can be slow (multi-GB load / one-time download); a long narration segment
    # runs ~4-10x realtime. Generous timeouts; a genuinely hung worker is killed + restarted.
    indextts2_worker_load_timeout: float = 600.0
    indextts2_worker_request_timeout: float = 600.0
    # OOM-safe: on a CUDA OOM (or dead/hung worker) kill + restart the worker and retry this many
    # times. Peak sits at the 8GB edge, so a long block can tip over; a fresh process == clean VRAM.
    indextts2_worker_max_restarts: int = 1
    # A real speech clip for the gated GPU smoke test (and the emotion audition script). Optional:
    # unset falls back to a synthetic tone, which proves plumbing but not voice quality.
    indextts2_test_reference: Path | None = None

    # Qwen3-TTS: a third local cloning engine, also a subprocess worker in its OWN env (it pins
    # torch 2.8/cu128 + transformers 5.15.1). The models dir holds the downloaded checkpoint dirs
    # Qwen3-TTS-12Hz-1.7B-Base (renders) and Qwen3-TTS-12Hz-1.7B-VoiceDesign (voice design).
    # Unset (None) until set up; the adapter fails loudly with an actionable message.
    qwen3tts_worker_python: Path | None = None
    qwen3tts_models_dir: Path | None = None
    # "fast" = faster-qwen3-tts (CUDA-graph decoding); "stock" = the reference qwen_tts package
    # (slower, the fallback if graph capture misbehaves). Different model_version: not bit-exact.
    qwen3tts_backend: Literal["fast", "stock"] = "fast"
    qwen3tts_language: str = "English"  # English, Auto, Chinese, Japanese, ... (case-insensitive)
    # The fast path's static KV cache: reference codes + both texts + the generated frames.
    qwen3tts_max_seq_len: int = 2048
    qwen3tts_worker_load_timeout: float = 600.0  # first load also captures the CUDA graphs
    qwen3tts_worker_request_timeout: float = 600.0
    qwen3tts_worker_max_restarts: int = 1  # kill + restart + retry on OOM / a dead or hung worker

    # Breeze TTS 2: a local cloning engine with voice direction, again a subprocess worker in its
    # OWN env (the repo pins torch 2.9.1/cu128 + transformers 4.57.3). Breeze is a source checkout,
    # not a package: the worker imports it from the repo dir and loads the weights from the
    # checkpoint dir (model_version fingerprints it). Unset (None) until set up; the adapter fails
    # loudly with an actionable message.
    breeze_worker_python: Path | None = None  # python.exe of the Breeze env
    breeze_repo_dir: Path | None = None  # the breeze-tts git checkout
    breeze_checkpoint_dir: Path | None = None  # the downloaded breeze-tts-2 weights
    # "decode" = depth decoder + codec + backbone decode compiled / as CUDA graphs (about 4x faster
    # than eager, +0.8 GB); "off" = plain eager execution, the fallback if compilation misbehaves.
    # Different model_version: the two are not bit-exact.
    breeze_fast: Literal["decode", "off"] = "decode"
    # The first load compiles the fast path (16-50 s; later starts reuse torch's inductor cache).
    breeze_worker_load_timeout: float = 600.0
    breeze_worker_request_timeout: float = 600.0
    breeze_worker_max_restarts: int = 1  # kill + restart + retry on OOM / a dead or hung worker

    # Per-segment emotion (F2). Opt-in, default OFF: when off, render/estimate IGNORE the
    # attribution's segment_emotions and settings stay byte-identical to a no-emotion render
    # (cache stable). When on, the quantized emotion folds into each dialogue segment's
    # settings_hash for engines that support it (Chatterbox/ElevenLabs; Kokoro degrades to
    # neutral). Attribution ALWAYS captures emotion under v5/v6 regardless of this flag.
    apply_emotion: bool = False

    # Text normalization (M3). Output changes auto-invalidate the segment cache via
    # normalized_text_hash; this string is for debuggability only, NOT part of the key.
    # v2 (F3): the per-book pronunciation lexicon respell pass joined apply_profile.
    # v3: kokoro drops a leading dash/ellipsis run that only carries an orphan "?"/"!".
    # v4: clock times ("12:00" -> "twelve o'clock"); breeze: list markers, opening number word
    #     capitalized, non-event round brackets folded, long unpunctuated repeats comma'd.
    normalization_version: str = "4"

    # GPU resource management (M3). One heavy model resident at a time on a single GPU.
    gpu_device: str = "cuda"
    whisper_device: str = "cpu"  # faster-whisper stays on CPU (M4) so it never contends
    gpu_unload_poll_timeout: float = 30.0  # wait for Ollama to free VRAM before loading TTS

    # Whisper validation (M4). LLM-style TTS (Chatterbox/Fish) must pass before assembly;
    # deterministic engines (Kokoro) skip it. CPU small/int8 so it never contends with TTS.
    validation_model_size: str = "small"
    validation_compute_type: str = "int8"
    validation_min_ratio: float = 0.85  # folded fuzzy similarity below which a segment fails
    validation_max_retries: int = 2  # re-synth attempts (new seed) before flagging for review

    # Assembly loudness normalization (M4). EBU R128 loudnorm; -18 LUFS suits audiobooks.
    loudness_enabled: bool = True
    loudness_target_lufs: float = -18.0
    loudness_true_peak: float = -1.5
    loudness_range: float = 11.0
    # Inter-voice loudness matching: one BS.1770 gain per voice per book (toward the narrator)
    # before the chapter loudnorm, so speaker changes don't jump in volume. The gain is clamped
    # to +/- voice_loudness_max_gain_db so a bad measurement can't blow a voice up.
    voice_loudness_match: bool = True
    voice_loudness_max_gain_db: float = Field(9.0, ge=0)

    # Duration (M4): narration pace for runtime estimates; atempo clamp for target-duration.
    narration_wpm: float = 150.0
    tempo_min: float = 0.85
    tempo_max: float = 1.3

    # Cloud keys: optional until their providers are explicitly enabled.
    anthropic_api_key: str | None = None
    elevenlabs_api_key: str | None = None
    # Premium attribution model (anthropic provider / hybrid escalation).
    anthropic_model: str = "claude-opus-4-8"

    # Cloud TTS (M5, ElevenLabs). Paid; renders go through the explicit cost gate. The key's
    # absence must not raise until the provider is actually used.
    elevenlabs_model_id: str = "eleven_multilingual_v2"
    # OPTIONAL USD/1k chars override for plan pricing; None = the per-model list rate from
    # ELEVENLABS_PRICE_PER_1K_CHARS (unknown model -> highest rate). When set it MUST be > 0:
    # paid-ness everywhere derives from cost_estimate(text) > 0, so a zero price would
    # silently disable the whole gate.
    elevenlabs_price_per_1k_chars: float | None = Field(None, gt=0)
    elevenlabs_max_voice_slots: int = 10  # tier-limited; evict LRU seiyuu voices past this

    # Cost gate (M6a). Hard ceiling on ONE render's paid total — no flag or token can
    # authorize past it; raise it here deliberately for a big cloud render. Quotes
    # (signed cost tokens) expire after the TTL; expiry just means re-estimating.
    render_max_usd: float = 25.0
    cost_quote_ttl_seconds: int = 900

    # HTTP API (M6b). Upload cap for EPUBs / reference audio / cover art; exposed to the
    # UI via /api/system limits so the client can refuse early instead of eating a 413.
    max_upload_bytes: int = Field(100 * 1024 * 1024, gt=0)
    # Host-header allowlist for the API (comma-separated; ports are ignored when matching,
    # so the Vite dev proxy's ``localhost:5173`` passes under "localhost"). DNS-rebinding
    # guard: without it, any website can resolve its own domain to 127.0.0.1 and drive the
    # paid endpoints same-origin. "testserver" is FastAPI TestClient's default Host; safe
    # to allow because public DNS cannot make a browser send a bare single-label
    # "testserver" Host. For LAN use (e.g. Listen on a tablet) add the machine's
    # IP/hostname in .env: API_ALLOWED_HOSTS=localhost,127.0.0.1,testserver,192.168.1.20
    api_allowed_hosts: str = "localhost,127.0.0.1,testserver"
    # `seiyuu serve`: its port on 127.0.0.1, and the built UI it serves.
    api_port: int = Field(8767, ge=1, le=65535)
    frontend_dist: Path = REPO_ROOT / "frontend" / "dist"
    # Public hosting through Cloudflare Tunnel + Access (api/access.py). All three or none: the
    # hostname is only answered once its login can be checked, and half a config won't start.
    # The team is the part before .cloudflareaccess.com; the AUD tag is that Access app's own.
    api_public_host: str = ""
    api_access_team: str = ""
    api_access_aud: str = ""

    # Engine borrowing (F1). Max seconds an audition waits for a running render to lend its
    # resident engine between segments before falling back to a soft gpu_busy_retry; also
    # the safety timeout the parked render waits for the borrower's done signal. ~30s
    # absorbs a Chatterbox segment + its CPU whisper validation without spurious refusals.
    borrow_grant_timeout_s: float = Field(30.0, gt=0)

    @property
    def public_host(self) -> str:
        """The bare lowercase hostname, however it was written."""
        host = self.api_public_host.strip().lower().split("://", 1)[-1]
        return host.split("/", 1)[0].split(":", 1)[0]

    @property
    def access_issuer(self) -> str:
        """https://<team>.cloudflareaccess.com, whether the team was written short or in full."""
        team = self.api_access_team.strip().lower().rstrip("/").split("://", 1)[-1]
        team = team.removesuffix(".cloudflareaccess.com")
        return f"https://{team}.cloudflareaccess.com" if team else ""

    @property
    def elevenlabs_effective_price_per_1k_chars(self) -> float:
        """The rate cost estimates actually use: override, else the model's list rate."""
        return elevenlabs_price_per_1k_chars(
            self.elevenlabs_model_id, self.elevenlabs_price_per_1k_chars
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
