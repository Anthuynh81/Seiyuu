"""GET /health, /system, /settings — liveness, operational truth, redacted config."""

import shutil
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import urlopen

from fastapi import APIRouter, Request

from seiyuu import __version__
from seiyuu.api.deps import GateDep, ReconciledDep, RegistryDep, SettingsDep, StoreDep
from seiyuu.api.errors import ApiError
from seiyuu.api.registry import catalog_ids
from seiyuu.api.routes.voices import GPU_JOB_KINDS
from seiyuu.api.schemas import (
    ApiLimits,
    AttributionDefaults,
    FreeGpuOut,
    HealthOut,
    JobOut,
    KeyStatus,
    OllamaStatus,
    SettingsView,
    SystemStatus,
)
from seiyuu.attribute.providers.local import (
    OllamaPreflightError,
    canonical_model_name,
    list_ollama_models,
)
from seiyuu.gpu import get_gpu_manager
from seiyuu.render.gate import FULL_RENDER_CONFIRM_BLOCKS
from seiyuu.repository import JobState
from seiyuu.services.clone_transcript import default_clone_engine

router = APIRouter(tags=["system"])


def _probe_ollama(base_url: str) -> bool:
    """GET the server root (not the /v1 path) with a short timeout. Any HTTP response
    means reachable; only a connection-level failure means down."""
    parts = urlsplit(base_url)
    root = f"{parts.scheme}://{parts.netloc}/"
    try:
        with urlopen(root, timeout=1.0):  # noqa: S310 — scheme/host come from settings
            return True
    except HTTPError:
        return True
    except OSError:
        return False


def _probe_model_installed(base_url: str, model: str) -> bool | None:
    """Is the local attribution model pulled? One /api/tags read (no generation, nothing
    loads onto the GPU); None when the tags list itself can't be read."""
    try:
        installed = list_ollama_models(base_url, timeout=1.0)
    except OllamaPreflightError:
        return None
    return canonical_model_name(model) in installed


@router.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    return HealthOut(status="ok", version=__version__)


@router.get("/system", response_model=SystemStatus)
def system_status(
    request: Request,
    cfg: SettingsDep,
    store: StoreDep,
    registry: RegistryDep,
    gate: GateDep,
    reconciled: ReconciledDep,
    probe: bool = False,
) -> SystemStatus:
    running = store.list_jobs(states=[JobState.RUNNING], limit=1)
    reachable = _probe_ollama(cfg.ollama_base_url) if probe else None
    model_installed = (
        _probe_model_installed(cfg.ollama_base_url, cfg.attribution_model) if reachable else None
    )
    return SystemStatus(
        gpu_resident=get_gpu_manager().resident,
        active_job=JobOut.from_job(running[0]) if running else None,
        queued_jobs=len(store.list_jobs(states=[JobState.QUEUED])),
        audition_in_flight=request.app.state.audition_slot.in_flight,
        reconciled_at_startup=reconciled,
        ffmpeg_available=shutil.which("ffmpeg") is not None,
        ollama=OllamaStatus(
            base_url=cfg.ollama_base_url,
            reachable=reachable,
            model_installed=model_installed,
        ),
        keys=KeyStatus(
            anthropic_configured=bool(cfg.anthropic_api_key),
            elevenlabs_configured=bool(cfg.elevenlabs_api_key),
        ),
        limits=ApiLimits(
            render_max_usd=cfg.render_max_usd,
            cost_quote_ttl_seconds=cfg.cost_quote_ttl_seconds,
            elevenlabs_max_voice_slots=cfg.elevenlabs_max_voice_slots,
            attribution_confidence_threshold=cfg.attribution_confidence_threshold,
            full_render_confirm_blocks=FULL_RENDER_CONFIRM_BLOCKS,
            max_upload_bytes=cfg.max_upload_bytes,
        ),
        attribution=AttributionDefaults(
            provider=cfg.attribution_provider,
            model=(
                cfg.attribution_model
                if cfg.attribution_provider == "local"
                else cfg.anthropic_model
            ),
            anthropic_model=cfg.anthropic_model,
            prompt_version=cfg.attribution_prompt_version,
            hybrid=cfg.attribution_hybrid,
        ),
        apply_emotion=cfg.apply_emotion,
        default_clone_engine=default_clone_engine(cfg),
        engines=catalog_ids(),
        version=__version__,
    )


@router.post("/system/free-gpu", response_model=FreeGpuOut)
def free_gpu(request: Request, store: StoreDep, gate: GateDep) -> FreeGpuOut:
    """Unload the resident TTS model now instead of lazily, so another local program (the
    Local AI Sandbox, before its own image or chat work) gets the card. Refused, never
    forced, while a GPU job is queued or running or an audition is synthesizing: the
    enqueue mutex stops a new job slipping in, and the heavy-work gate is the backstop."""
    with request.app.state.enqueue_mutex:
        live = store.list_jobs(states=[JobState.QUEUED, JobState.RUNNING])
        gpu_job = next((j for j in live if j.kind in GPU_JOB_KINDS), None)
        if gpu_job is not None:
            raise ApiError(
                409,
                "gpu_busy",
                f"a {gpu_job.kind.value} job is {gpu_job.state.value}; it needs the GPU",
                detail=JobOut.from_job(gpu_job).model_dump(mode="json"),
            )
        with gate.try_hold("free-gpu") as held:
            if not held:
                raise ApiError(409, "gpu_busy", f"the GPU is in use ({gate.holder or 'busy'})")
            gpu = get_gpu_manager()
            was = gpu.resident
            gpu.free_all()
    return FreeGpuOut(freed=was)


@router.get("/settings", response_model=SettingsView)
def settings_view(cfg: SettingsDep) -> SettingsView:
    return SettingsView(
        books_dir=str(cfg.books_dir),
        output_dir=str(cfg.output_dir),
        voices_dir=str(cfg.voices_dir),
        data_dir=str(cfg.data_dir),
        tts_engine=cfg.tts_engine,
        kokoro_default_voice=cfg.kokoro_default_voice,
        attribution_provider=cfg.attribution_provider,
        attribution_model=cfg.attribution_model,
        attribution_prompt_version=cfg.attribution_prompt_version,
        attribution_hybrid=cfg.attribution_hybrid,
        apply_emotion=cfg.apply_emotion,
        narration_wpm=cfg.narration_wpm,
        render_max_usd=cfg.render_max_usd,
        cost_quote_ttl_seconds=cfg.cost_quote_ttl_seconds,
        elevenlabs_model_id=cfg.elevenlabs_model_id,
        elevenlabs_price_per_1k_chars=cfg.elevenlabs_effective_price_per_1k_chars,
        elevenlabs_max_voice_slots=cfg.elevenlabs_max_voice_slots,
        anthropic_key_configured=bool(cfg.anthropic_api_key),
        elevenlabs_key_configured=bool(cfg.elevenlabs_api_key),
    )
