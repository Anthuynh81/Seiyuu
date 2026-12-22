"""Voice design: describe a voice, hear the takes Qwen3-TTS VoiceDesign makes, keep one.

POST /designs              start a design (a ``design`` GPU job makes the takes)
GET  /designs              the unfinished ones: started by the user, nothing kept yet
GET  /designs/{id}         the takes so far, scored, with the recommended one
POST /designs/{id}/resume  make the missing takes
DELETE /designs/{id}       discard an unfinished design and its takes
GET  /designs/{id}/takes/{k}.wav
POST /designs/{id}/keep    make a take a library voice (CLONED, engine qwen3tts)

The job's subject is ``design:{id}`` in the book column (the warm-up overload), so it never
reads as a book's job. The flow itself lives in ``services/voice_design.py``.
"""

from pathlib import Path

from fastapi import APIRouter, Request, Response
from fastapi.responses import FileResponse

from seiyuu.api.deps import RunnerDep, SettingsDep, StoreDep
from seiyuu.api.enqueue import enqueue_job
from seiyuu.api.errors import ApiError
from seiyuu.api.schemas import (
    DesignCreate,
    DesignKeep,
    DesignOut,
    DesignsOut,
    DesignStartedOut,
    DesignTakeOut,
    JobOut,
    VoiceOut,
)
from seiyuu.normalize import normalize_text
from seiyuu.repository import Job, JobKind, JobState, JobStore
from seiyuu.services import ServiceError
from seiyuu.services.clone_transcript import default_clone_engine
from seiyuu.services.voice_design import (
    DEFAULT_SAMPLE_TEXT,
    DesignRecord,
    design_dir,
    design_engine,
    discard_design,
    is_incomplete,
    keep_take,
    load_record,
    start_design,
    take_path,
    unfinished_designs,
)
from seiyuu.voices import VoiceLibrary

router = APIRouter(tags=["design"])


def _dir_or_404(cfg, design_id: str):
    try:
        directory = design_dir(cfg.data_dir, design_id)
    except ServiceError as exc:
        raise ApiError(404, "not_found", str(exc)) from exc
    if not directory.is_dir():
        raise ApiError(404, "not_found", f"no voice design {design_id!r}")
    return directory


def _record_or_error(directory: Path) -> DesignRecord:
    try:
        return load_record(directory)
    except ServiceError as exc:  # what is left of a discarded design
        raise ApiError(404, "not_found", str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise ApiError(
            500, "corrupt_artifact", f"corrupt voice design under {directory}: {exc}"
        ) from exc


def _subject(design_id: str) -> str:
    return f"design:{design_id}"  # documented subject-id overload of the job's book_id


def _live_jobs(store: JobStore, design_id: str | None = None) -> dict[str, Job]:
    """The queued/running design jobs by subject, for one design or for all of them."""
    live = store.list_jobs(
        book_id=None if design_id is None else _subject(design_id),
        states=[JobState.QUEUED, JobState.RUNNING],
    )
    return {j.book_id: j for j in live if j.kind is JobKind.DESIGN}


def _refuse_while_made(store: JobStore, design_id: str) -> None:
    job = _live_jobs(store, design_id).get(_subject(design_id))
    if job is not None:
        raise ApiError(
            409,
            "conflict",
            f"the takes of design {design_id!r} are being made (job {job.state.value}); "
            "wait for it or cancel it",
            detail=JobOut.from_job(job).model_dump(mode="json"),
        )


def _design_out(record: DesignRecord, job: Job | None = None) -> DesignOut:
    """``job`` is the live job making its takes, if there is one."""
    base = f"/api/designs/{record.design_id}/takes"
    return DesignOut(
        design_id=record.design_id,
        name=record.name,
        description=record.description,
        text=record.text,
        takes_requested=record.takes_requested,
        takes=[
            DesignTakeOut(
                take=t.take,
                seconds=t.seconds,
                wpm=t.wpm,
                in_pace=t.in_pace,
                ok=t.ok,
                score=t.score,
                reason=t.reason,
                audio_url=f"{base}/{t.take}.wav",
                kept_voice_id=record.kept.get(t.take),
            )
            for t in record.takes
        ],
        recommended=record.recommended,
        created_at=record.created_at,
        for_character=record.for_character,
        live_job_id=job.job_id if job else None,
        incomplete=is_incomplete(record),
    )


@router.post("/designs", response_model=DesignStartedOut, status_code=202)
def create_design(
    body: DesignCreate,
    request: Request,
    response: Response,
    cfg: SettingsDep,
    store: StoreDep,
    runner: RunnerDep,
) -> DesignStartedOut:
    """Record the description and queue the takes. The line is normalized exactly as a render
    would speak it, so a take that passes the speech check said precisely the text it binds."""
    designer = design_engine(cfg)  # Breeze where it is set up, else Qwen
    text = normalize_text(body.sample_text or DEFAULT_SAMPLE_TEXT, profile=designer)
    try:
        record = start_design(
            cfg.data_dir,
            name=body.name,
            description=body.description,
            text=text,
            takes=body.takes,
            designer=designer,
            for_character=body.for_character,
        )
    except ServiceError as exc:
        raise ApiError(422, "invalid", str(exc)) from exc
    job = enqueue_job(
        store=store,
        runner=runner,
        mutex=request.app.state.enqueue_mutex,
        book_id=_subject(record.design_id),
        kind=JobKind.DESIGN,
        params={"design_id": record.design_id},
    )
    response.headers["Location"] = f"/api/designs/{record.design_id}"
    return DesignStartedOut(design=_design_out(record, job), job=JobOut.from_job(job))


@router.get("/designs", response_model=DesignsOut)
def list_designs(cfg: SettingsDep, store: StoreDep) -> DesignsOut:
    """Voices still waiting for the user to pick a take, newest first."""
    jobs = _live_jobs(store)
    return DesignsOut(
        designs=[
            _design_out(record, jobs.get(_subject(record.design_id)))
            for record in unfinished_designs(cfg.data_dir)
        ]
    )


@router.get("/designs/{design_id}", response_model=DesignOut)
def get_design(design_id: str, cfg: SettingsDep, store: StoreDep) -> DesignOut:
    record = _record_or_error(_dir_or_404(cfg, design_id))
    return _design_out(record, _live_jobs(store, design_id).get(_subject(design_id)))


@router.post("/designs/{design_id}/resume", response_model=DesignStartedOut, status_code=202)
def resume_design(
    design_id: str,
    request: Request,
    response: Response,
    cfg: SettingsDep,
    store: StoreDep,
    runner: RunnerDep,
) -> DesignStartedOut:
    """Queue the job again for the takes a cancelled or failed run did not make."""

    def can_resume() -> None:
        # under the enqueue mutex, which a discard holds too: it can't vanish before it is queued
        record = _record_or_error(_dir_or_404(cfg, design_id))
        _refuse_while_made(store, design_id)
        if not is_incomplete(record):
            raise ApiError(409, "conflict", f"design {design_id!r} has all its takes")

    job = enqueue_job(
        store=store,
        runner=runner,
        mutex=request.app.state.enqueue_mutex,
        book_id=_subject(design_id),
        kind=JobKind.DESIGN,
        params={"design_id": design_id},
        precheck=can_resume,
    )
    record = _record_or_error(_dir_or_404(cfg, design_id))
    response.headers["Location"] = f"/api/designs/{design_id}"
    return DesignStartedOut(design=_design_out(record, job), job=JobOut.from_job(job))


@router.delete("/designs/{design_id}", status_code=204)
def delete_design(design_id: str, request: Request, cfg: SettingsDep, store: StoreDep) -> None:
    """Discard an unfinished design. One with a kept take, or made while designing a book's
    cast, is where another take can still be swapped in from, so those stay."""
    directory = _dir_or_404(cfg, design_id)
    # no job may be queued for it, and no take kept from it, between the checks and the delete
    with request.app.state.enqueue_mutex, request.app.state.voices_mutex:
        record = _record_or_error(directory)
        _refuse_while_made(store, design_id)
        if record.kept:
            raise ApiError(409, "conflict", f"a take of design {design_id!r} was already kept")
        if record.origin != "user":
            raise ApiError(
                409, "conflict", f"design {design_id!r} was not started from the New voice window"
            )
        discard_design(directory)


@router.get("/designs/{design_id}/takes/{take}.wav")
def design_take_wav(design_id: str, take: int, cfg: SettingsDep) -> FileResponse:
    path = take_path(_dir_or_404(cfg, design_id), take)
    if not path.is_file():
        raise ApiError(404, "not_found", f"design {design_id!r} has no take {take} yet")
    return FileResponse(path, media_type="audio/wav", filename=f"design_{design_id}_take{take}.wav")


@router.post("/designs/{design_id}/keep", response_model=VoiceOut, status_code=201)
def keep_design_take(
    design_id: str, body: DesignKeep, request: Request, response: Response, cfg: SettingsDep
) -> VoiceOut:
    """Make one take a library voice: a consent-recorded CLONED voice cloned from it, on the
    default cloning engine (Breeze where it is set up, else Qwen3-TTS)."""
    directory = _dir_or_404(cfg, design_id)
    library = VoiceLibrary(cfg.voices_dir)
    with request.app.state.voices_mutex:
        try:
            meta = keep_take(
                directory,
                body.take,
                library=library,
                name=body.name,
                engine=default_clone_engine(cfg),
            )
        except ServiceError as exc:
            code = "conflict" if "already exists" in str(exc) else "invalid"
            raise ApiError(409 if code == "conflict" else 422, code, str(exc)) from exc
    response.headers["Location"] = f"/api/voices/{meta.voice_id}"
    return VoiceOut(**meta.model_dump(), has_audition=False)
