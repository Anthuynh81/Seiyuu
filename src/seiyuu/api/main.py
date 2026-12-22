"""FastAPI app factory. Run: ``uvicorn seiyuu.api.main:app`` (exactly ONE worker).

The lifespan owns the singletons, in scoping-doc order: Settings -> JobStore ->
EngineRegistry -> HeavyWorkGate -> handler map -> JobRunner. ``runner.start()``
reconciles the store BEFORE any request is served, so the UI never sees a ghost job.
``--reload`` and ``workers>1`` are unsupported outside development — a duplicate
process would reconcile-kill live job rows and break every process-local primitive
(GPU manager lock, runner queue, heavy-work gate).
"""

import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from starlette.middleware.trustedhost import TrustedHostMiddleware

from seiyuu import __version__
from seiyuu.api.access import AccessGuard, Verifier, build_verifier
from seiyuu.api.concurrency import AuditionSlot, BorrowBroker, HeavyWorkGate
from seiyuu.api.errors import register_error_handlers
from seiyuu.api.frontend import install_frontend
from seiyuu.api.handlers import build_handlers
from seiyuu.api.origin import OriginGuard
from seiyuu.api.registry import EngineRegistry
from seiyuu.api.routes import books as books_routes
from seiyuu.api.routes import cast_plan as cast_plan_routes
from seiyuu.api.routes import design as design_routes
from seiyuu.api.routes import engines as engines_routes
from seiyuu.api.routes import jobs as jobs_routes
from seiyuu.api.routes import lexicon as lexicon_routes
from seiyuu.api.routes import render as render_routes
from seiyuu.api.routes import review as review_routes
from seiyuu.api.routes import series as series_routes
from seiyuu.api.routes import system as system_routes
from seiyuu.api.routes import voices as voices_routes
from seiyuu.gpu import get_gpu_manager
from seiyuu.jobs import JobRunner
from seiyuu.repository import JobStore
from seiyuu.repository.jobs import JOBS_DB_NAME
from seiyuu.services.clone_draft import purge_old_drafts
from seiyuu.settings import Settings, get_settings
from seiyuu.validate import Validator

logger = logging.getLogger(__name__)

_SHUTDOWN_TIMEOUT_SECONDS = 10.0


def create_app(
    *, settings: Settings | None = None, access_verifier: Verifier | None = None
) -> FastAPI:
    """App factory. ``settings`` is injectable for tests; production resolves the
    process-wide singleton at construction (the host allowlist — middleware must
    exist before startup) and at startup (everything else); ``get_settings()`` is
    cached, so both paths see the same instance. ``access_verifier`` replaces the one
    built from settings (tests sign their own tokens)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        cfg = settings or get_settings()
        store = JobStore(cfg.data_dir / JOBS_DB_NAME)
        registry = EngineRegistry(cfg)
        gate = HeavyWorkGate()
        # F1 engine-borrowing rendezvous: a running render lends its resident engine to a
        # waiting audition between its segments. Process-local singleton, like the gate.
        broker = BorrowBroker(grant_timeout_s=cfg.borrow_grant_timeout_s)
        runner = JobRunner(store, build_handlers(cfg, registry, gate, broker))
        reconciled = runner.start()  # reconcile FIRST — before any request is served
        if reconciled:
            logger.info("startup reconcile settled %d orphaned job row(s)", reconciled)
        # an unsaved clone is a recording of someone: one left behind by a lost page must not
        # wait for the next clone to be cleared away
        purge_old_drafts(cfg.voices_dir)
        app.state.settings = cfg
        app.state.store = store
        app.state.registry = registry
        app.state.gate = gate
        app.state.borrow_broker = broker
        app.state.runner = runner
        app.state.reconciled_at_startup = reconciled
        # Shared by every job-creating route (and the M6b-6 audition busy-check) so the
        # dedupe check-then-act cannot race a concurrent enqueue.
        app.state.enqueue_mutex = threading.Lock()
        # Serializes assignment writes against voice deletion (M6b-6): a voice must not
        # vanish between an assignment's validation and its durable write.
        app.state.voices_mutex = threading.Lock()
        # Serializes read-modify-write on the global series.json (F5) so concurrent series
        # edits (link, add-book, save-cast) can't clobber each other.
        app.state.series_mutex = threading.Lock()
        app.state.audition_slot = AuditionSlot()
        # F2 forced alignment: ONE process-shared whisper aligner (lazy model load) + one lock
        # so read-along requests serialize. Pinned to CPU/int8 REGARDLESS of whisper_device: this
        # runs on request threads CONCURRENTLY with renders (Listen-while-rendering), so honoring
        # a cuda opt-in would load whisper onto the GPU behind the resource manager's back and
        # contend with the resident TTS model — breaking the one-heavy-model rule (sign-off D3).
        app.state.aligner = Validator(
            model_size=cfg.validation_model_size,
            device="cpu",
            compute_type="int8",
            min_ratio=cfg.validation_min_ratio,
        )
        app.state.align_lock = threading.Lock()
        try:
            yield
        finally:
            stopped = runner.stop(cancel_pending=True, timeout=_SHUTDOWN_TIMEOUT_SECONDS)
            if stopped:
                try:
                    get_gpu_manager().free_all()
                except Exception:
                    logger.exception("freeing the GPU at shutdown failed")
            else:
                # Logged, not raised (scoping doc): the daemon thread dies with the
                # process and the next startup's reconcile settles its row. free_all()
                # is SKIPPED — the stuck handler may hold the manager lock (acquire
                # holds it for its whole body), and blocking here would hang shutdown
                # far past the timeout; the process exit frees VRAM anyway.
                logger.warning(
                    "job runner worker did not exit within %.0fs; skipping GPU free "
                    "(its row settles at the next startup reconcile)",
                    _SHUTDOWN_TIMEOUT_SECONDS,
                )

    app = FastAPI(title="Seiyuu API", version=__version__, lifespan=lifespan)
    # DNS-rebinding guard: a malicious page can resolve its own domain to 127.0.0.1 and
    # reach this money-spending API same-origin, so only allowlisted Host headers pass
    # (ports are stripped when matching — the Vite proxy's localhost:5173 is fine). The
    # rejection is the middleware's plain-text 400, NOT the JSON envelope: it fires
    # before routing, and the legitimate frontend's Host is always allowed, so no real
    # client ever sees it.
    host_cfg = settings or get_settings()
    allowed_hosts = [h.strip() for h in host_cfg.api_allowed_hosts.split(",") if h.strip()]
    if not allowed_hosts:
        # TrustedHostMiddleware treats an empty allowlist as deny-ALL: every request
        # would get its bare 400 with no route ever reached — a silent total lockout.
        # Repo policy is to fail loudly instead, at construction, naming the setting.
        default = Settings.model_fields["api_allowed_hosts"].default
        raise ValueError(
            "API_ALLOWED_HOSTS parsed to an empty host allowlist, which would reject "
            "every request to the API. Set it to a comma-separated list of hosts "
            f"(default: {default!r}) or unset it to use the default."
        )
    # The public hostname is only answered once its login can be checked: build_verifier refuses
    # a partial config, so public_host here means a verifier exists.
    verifier = access_verifier or build_verifier(host_cfg)
    public_host = host_cfg.public_host if verifier is not None else ""
    if public_host:
        allowed_hosts.append(public_host)
    # Starlette runs the last added middleware first: Host, then the login, then Origin.
    app.add_middleware(OriginGuard)
    app.add_middleware(AccessGuard, public_host=public_host, verifier=verifier)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)
    register_error_handlers(app)
    install_frontend(app, host_cfg.frontend_dist)
    app.include_router(system_routes.router, prefix="/api")
    app.include_router(engines_routes.router, prefix="/api")
    app.include_router(jobs_routes.router, prefix="/api")
    app.include_router(books_routes.router, prefix="/api")
    app.include_router(lexicon_routes.router, prefix="/api")
    app.include_router(review_routes.router, prefix="/api")
    app.include_router(render_routes.router, prefix="/api")
    app.include_router(series_routes.router, prefix="/api")
    app.include_router(voices_routes.router, prefix="/api")
    app.include_router(design_routes.router, prefix="/api")
    app.include_router(cast_plan_routes.router, prefix="/api")
    return app


app = create_app()
