"""Voice design: describe a voice, design scored takes (Qwen3-TTS VoiceDesign), keep one.

No GPU and no whisper: the designer engine and the speech check are fakes. The GPU manager is
the real one (it only sees a fake engine), so the acquire/free discipline is exercised.
"""

import json
import time
from contextlib import contextmanager
from datetime import datetime, timedelta

import numpy as np
import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from fake_engine import FakeEngine
from seiyuu.api.main import create_app
from seiyuu.cli import main
from seiyuu.engines.audio import AudioFile
from seiyuu.engines.qwen3tts_engine import REF_TEXT_DIGEST_KEY, reference_text_digest
from seiyuu.repository import JobKind, JobState
from seiyuu.services import ServiceError
from seiyuu.services.voice_design import (
    CONSENT_TEXT,
    MAX_TAKES,
    SOURCE,
    design_dir,
    is_incomplete,
    keep_take,
    load_record,
    run_design,
    save_record,
    start_design,
    take_path,
    take_seed,
)
from seiyuu.validate.models import ValidationResult
from seiyuu.voices import VoiceLibrary
from test_api_m6b1 import make_settings

TEXT = "one two three four five six seven eight nine ten"  # 10 words


class Designer(FakeEngine):
    """design_voice speaks at the scripted pace (wpm) per call, in order."""

    engine_id = "qwen3tts"

    def __init__(self, paces=(175.0, 175.0, 175.0)) -> None:
        super().__init__()
        self.paces = list(paces)
        self.designs: list[tuple[str, str, int]] = []

    def design_voice(self, text, description, *, seed, settings=None):
        wpm = self.paces[len(self.designs) % len(self.paces)]
        self.designs.append((text, description, seed))
        seconds = len(text.split()) / wpm * 60.0
        return AudioFile(samples=np.zeros(int(seconds * 24_000), dtype=np.float32))


class Checker:
    """validate() returns the scripted pass/fail per call, in order."""

    def __init__(self, oks=(True, True, True)) -> None:
        self.oks = list(oks)
        self.calls = 0

    def validate(self, path, text):
        ok = self.oks[self.calls % len(self.oks)]
        self.calls += 1
        return ValidationResult(
            ok=ok,
            score=0.98 if ok else 0.4,
            transcript=text if ok else "one two",
            expected=text,
            reason=None if ok else "dropped words",
        )


class Gpu:
    def __init__(self) -> None:
        self.acquired: list[str] = []
        self.freed = 0

    @contextmanager
    def acquire(self, engine, label):
        self.acquired.append(label)
        yield engine

    def free_all(self):
        self.freed += 1


def _start(tmp_path, takes=3):
    record = start_design(
        tmp_path, name="Janitor", description="gruff old janitor", text=TEXT, takes=takes
    )
    return record, design_dir(tmp_path, record.design_id)


# -- the service --------------------------------------------------------------------------------


def test_run_design_scores_every_take_and_recommends_the_best(tmp_path):
    record, directory = _start(tmp_path)
    engine, checker, gpu = (
        Designer(paces=(260.0, 175.0, 150.0)),
        Checker((True, True, False)),
        Gpu(),
    )
    messages: list[str] = []
    done = run_design(
        directory, engine=engine, validator=checker, gpu=gpu, progress=messages.append
    )

    assert [t.take for t in done.takes] == [1, 2, 3]
    assert [s for _t, _d, s in engine.designs] == [
        take_seed(record.design_id, k) for k in (1, 2, 3)
    ]
    assert all(d == "gruff old janitor" and t == TEXT for t, d, _s in engine.designs)
    assert [t.in_pace for t in done.takes] == [False, True, True]
    assert done.recommended == 2  # passes the speech check AND in pace beats a too-fast pass
    assert all(take_path(directory, k).is_file() for k in (1, 2, 3))
    assert load_record(directory).recommended == 2  # persisted
    assert gpu.freed == 1  # VoiceDesign is unloaded once, at the end
    assert "designing take 1 of 3" in messages and "checking take 3 of 3" in messages


def test_a_canceled_design_keeps_its_takes_and_a_rerun_makes_only_the_rest(tmp_path):
    _record, directory = _start(tmp_path)
    engine, gpu = Designer(), Gpu()
    calls = {"n": 0}

    def cancel_on_third():
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("canceled")

    with pytest.raises(RuntimeError, match="canceled"):
        run_design(
            directory, engine=engine, validator=Checker(), gpu=gpu, check_cancel=cancel_on_third
        )
    assert [t.take for t in load_record(directory).takes] == [1, 2]
    assert gpu.freed == 1  # freed even on the way out

    done = run_design(directory, engine=engine, validator=Checker(), gpu=Gpu())
    assert [t.take for t in done.takes] == [1, 2, 3]
    assert len(engine.designs) == 3  # takes 1-2 were not designed again


def test_keep_a_passing_take_makes_a_consented_qwen_voice_with_its_transcript(tmp_path):
    record, directory = _start(tmp_path)
    run_design(directory, engine=Designer(), validator=Checker(), gpu=Gpu())
    lib = VoiceLibrary(tmp_path / "voices")

    meta = keep_take(directory, 2, library=lib, name="Old Janitor")

    assert meta.kind.value == "cloned" and meta.engine == "qwen3tts" and meta.source == SOURCE
    assert meta.name == "Old Janitor" and meta.seed == take_seed(record.design_id, 2)
    assert meta.consent.statement == CONSENT_TEXT
    lib.verify_consent(lib.load(meta.voice_id))  # the attestation binds the published copy
    ref = lib.reference_path(meta.voice_id)
    assert ref.read_bytes() == take_path(directory, 2).read_bytes()
    assert ref.with_name("reference.txt").read_text(encoding="utf-8") == TEXT + "\n"
    digest = reference_text_digest(meta.consent.reference_sha256, TEXT)
    assert meta.settings == {"qwen3tts": {REF_TEXT_DIGEST_KEY: digest}}
    assert load_record(directory).kept == {2: meta.voice_id}


def test_keep_a_flagged_take_clones_from_the_sound_alone(tmp_path):
    _record, directory = _start(tmp_path, takes=1)
    run_design(directory, engine=Designer(), validator=Checker((False,)), gpu=Gpu())
    lib = VoiceLibrary(tmp_path / "voices")
    meta = keep_take(directory, 1, library=lib)
    assert meta.settings == {} and meta.name == "Janitor"
    assert not lib.reference_path(meta.voice_id).with_name("reference.txt").exists()


def test_a_kept_take_can_clone_on_breeze_while_qwen_designed_it(tmp_path):
    # The engine a kept voice clones on is independent of the engine that designed the take.
    _record, directory = _start(tmp_path)
    run_design(directory, engine=Designer(), validator=Checker(), gpu=Gpu())
    lib = VoiceLibrary(tmp_path / "voices")
    meta = keep_take(directory, 1, library=lib, engine="breeze")
    assert meta.engine == "breeze" and meta.source == SOURCE  # still a Qwen-designed voice
    digest = reference_text_digest(meta.consent.reference_sha256, TEXT)
    assert meta.settings == {"breeze": {REF_TEXT_DIGEST_KEY: digest}}  # where Breeze reads it
    ref = lib.reference_path(meta.voice_id)
    assert ref.with_name("reference.txt").read_text(encoding="utf-8") == TEXT + "\n"


def test_a_flagged_take_is_never_kept_as_a_breeze_voice(tmp_path):
    # Breeze cannot clone without a transcript, and a flagged take's text is not known to be
    # what it says: it stays a Qwen voice cloned from the sound alone, as before.
    _record, directory = _start(tmp_path, takes=1)
    run_design(directory, engine=Designer(), validator=Checker((False,)), gpu=Gpu())
    lib = VoiceLibrary(tmp_path / "voices")
    meta = keep_take(directory, 1, library=lib, engine="breeze")
    assert meta.engine == "qwen3tts" and meta.settings == {}
    assert not lib.reference_path(meta.voice_id).with_name("reference.txt").exists()


def test_keep_refuses_a_missing_take_and_an_existing_voice(tmp_path):
    _record, directory = _start(tmp_path, takes=1)
    run_design(directory, engine=Designer(), validator=Checker(), gpu=Gpu())
    lib = VoiceLibrary(tmp_path / "voices")
    with pytest.raises(ServiceError, match="no take 2"):
        keep_take(directory, 2, library=lib)
    keep_take(directory, 1, library=lib, voice_id="janitor")
    with pytest.raises(ServiceError, match="already exists"):
        keep_take(directory, 1, library=lib, voice_id="janitor")


def test_design_ids_are_validated(tmp_path):
    with pytest.raises(ServiceError, match="invalid design id"):
        design_dir(tmp_path, "../voices")


def test_a_design_needs_a_description_and_a_line(tmp_path):
    with pytest.raises(ServiceError, match="description"):
        start_design(tmp_path, name="x", description=" ", text=TEXT, takes=1)
    with pytest.raises(ServiceError, match="sample line"):
        start_design(tmp_path, name="x", description="calm", text="", takes=1)


# -- API ----------------------------------------------------------------------------------------


@pytest.fixture
def client(tmp_path, monkeypatch):
    designer = Designer()
    monkeypatch.setattr("seiyuu.api.registry.get_engine", lambda engine_id, **kw: designer)
    monkeypatch.setattr("seiyuu.validate.Validator", lambda **kw: Checker())
    app = create_app(settings=make_settings(tmp_path))
    with TestClient(app) as c:
        c.app = app
        c.designer = designer
        yield c


def _wait_terminal(client, job_id, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.app.state.store.get(job_id)
        if job.is_terminal:
            return job
        time.sleep(0.02)
    pytest.fail(f"job {job_id} not terminal: {client.app.state.store.get(job_id)}")


def test_api_design_flow_start_listen_keep(client):
    resp = client.post(
        "/api/designs", json={"name": "Janitor", "description": "gruff old janitor", "takes": 2}
    )
    assert resp.status_code == 202, resp.text
    body = resp.json()
    design_id = body["design"]["design_id"]
    assert resp.headers["location"] == f"/api/designs/{design_id}"
    assert body["job"]["kind"] == "design" and body["job"]["book_id"] == f"design:{design_id}"
    assert body["design"]["takes"] == []  # the job makes them
    assert body["design"]["text"].startswith("I didn't expect")  # the default line

    job = _wait_terminal(client, body["job"]["job_id"])
    assert job.state is JobState.SUCCEEDED, job.error

    design = client.get(f"/api/designs/{design_id}").json()
    assert [t["take"] for t in design["takes"]] == [1, 2]
    assert design["recommended"] in (1, 2)
    url = design["takes"][0]["audio_url"]
    assert url == f"/api/designs/{design_id}/takes/1.wav"
    wav = client.get(url)
    assert wav.status_code == 200 and wav.headers["content-type"] == "audio/wav"

    kept = client.post(f"/api/designs/{design_id}/keep", json={"take": 1, "name": "Mr. Kwon"})
    assert kept.status_code == 201, kept.text
    voice = kept.json()
    assert voice["engine"] == "qwen3tts" and voice["name"] == "Mr. Kwon"
    assert kept.headers["location"] == f"/api/voices/{voice['voice_id']}"
    listed = {v["voice_id"] for v in client.get("/api/voices").json()["voices"]}
    assert voice["voice_id"] in listed
    again = client.get(f"/api/designs/{design_id}").json()
    assert again["takes"][0]["kept_voice_id"] == voice["voice_id"]


def test_api_design_uses_the_typed_line_normalized_for_qwen(client):
    resp = client.post(
        "/api/designs",
        json={
            "name": "N",
            "description": "calm narrator",
            "sample_text": "It cost $5.",
            "takes": 1,
        },
    )
    assert resp.json()["design"]["text"] == "It cost five dollars."
    _wait_terminal(client, resp.json()["job"]["job_id"])
    assert client.designer.designs[0][0] == "It cost five dollars."


def test_api_design_validation_and_missing(client):
    assert client.post("/api/designs", json={"name": "x", "description": "ok"}).status_code == 422
    too_many = {"name": "x", "description": "calm", "takes": 9}
    assert client.post("/api/designs", json=too_many).status_code == 422
    assert client.get("/api/designs/000000000000").status_code == 404
    assert client.get("/api/designs/not-an-id").status_code == 404
    assert client.get("/api/designs/000000000000/takes/1.wav").status_code == 404
    keep = client.post("/api/designs/000000000000/keep", json={"take": 1})
    assert keep.status_code == 404


# -- CLI ----------------------------------------------------------------------------------------


def test_cli_design_keeps_the_recommended_take(tmp_path, monkeypatch):
    designer = Designer(paces=(260.0, 175.0, 175.0))
    monkeypatch.setattr("seiyuu.engines.get_engine", lambda engine_id, **kw: designer)
    monkeypatch.setattr("seiyuu.validate.Validator", lambda **kw: Checker())
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    from seiyuu.settings import get_settings

    get_settings.cache_clear()
    voices = tmp_path / "voices"
    result = CliRunner().invoke(
        main,
        ["voice", "design", "Janitor", "--description", "gruff old janitor",
         "--voices-dir", str(voices)],
    )  # fmt: skip
    get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    assert "take 2: " in result.output and "(recommended)" in result.output
    assert "kept take 2 as voice" in result.output
    (meta,) = VoiceLibrary(voices).list_voices()
    assert meta.engine == "qwen3tts" and meta.name == "Janitor"


def test_cli_design_keep_none_only_lists(tmp_path, monkeypatch):
    monkeypatch.setattr("seiyuu.engines.get_engine", lambda engine_id, **kw: Designer())
    monkeypatch.setattr("seiyuu.validate.Validator", lambda **kw: Checker())
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    from seiyuu.settings import get_settings

    get_settings.cache_clear()
    voices = tmp_path / "voices"
    result = CliRunner().invoke(
        main,
        ["voice", "design", "J", "--description", "calm", "--takes", "1", "--keep", "none",
         "--voices-dir", str(voices)],
    )  # fmt: skip
    get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    assert not voices.exists() or VoiceLibrary(voices).list_voices() == []


# -- which engine designs, and a pick that needs no listening ----------------------------------


class BreezeDesigner(Designer):
    engine_id = "breeze"


def test_the_designer_is_the_default_cloning_engine(monkeypatch):
    from seiyuu.services.voice_design import design_engine

    assert design_engine(object()) == "qwen3tts"  # Breeze not set up (the suite's baseline)
    monkeypatch.setattr("seiyuu.services.clone_transcript.breeze_ready", lambda _cfg: True)
    assert design_engine(object()) == "breeze"


def test_a_design_remembers_its_designer_and_refuses_another(tmp_path):
    record = start_design(
        tmp_path / "data", name="Janitor", description="gruff", text=TEXT, takes=2,
        designer="breeze",
    )  # fmt: skip
    directory = design_dir(tmp_path / "data", record.design_id)
    assert load_record(directory).designer == "breeze"
    with pytest.raises(ServiceError, match="was started with breeze"):
        run_design(directory, engine=Designer(), validator=Checker(), gpu=Gpu())
    gpu = Gpu()
    done = run_design(directory, engine=BreezeDesigner(), validator=Checker(), gpu=gpu)
    assert len(done.takes) == 2 and gpu.acquired == ["breeze:design", "breeze:design"]
    with pytest.raises(ServiceError, match="cannot design voices"):
        start_design(tmp_path / "data", name="x", description="y", text=TEXT, takes=1,
                     designer="kokoro")  # fmt: skip


def test_an_older_design_record_is_a_qwen_design(tmp_path):
    record, directory = _start(tmp_path)
    raw = json.loads((directory / "design.json").read_text(encoding="utf-8"))
    del raw["designer"]  # written before the designer was a choice
    (directory / "design.json").write_text(json.dumps(raw), encoding="utf-8")
    assert load_record(directory).designer == "qwen3tts"


def test_more_takes_are_made_until_one_passes_the_speech_check(tmp_path):
    # asked for 2, both flagged: a third is made, it passes, and it is the one recommended
    _record, directory = _start(tmp_path, takes=2)
    engine = Designer()
    messages: list[str] = []
    done = run_design(
        directory, engine=engine, validator=Checker((False, False, True)), gpu=Gpu(),
        progress=messages.append,
    )  # fmt: skip
    assert [t.take for t in done.takes] == [1, 2, 3] and [t.ok for t in done.takes][-1]
    assert done.recommended == 3 and len(engine.designs) == 3
    assert "no take passed the speech check yet: designing take 3" in messages
    # a rerun changes nothing: a take that can be kept already exists
    again = Designer()
    assert run_design(directory, engine=again, validator=Checker(), gpu=Gpu()).recommended == 3
    assert again.designs == []


def test_extra_takes_stop_at_the_limit_when_none_ever_passes(tmp_path):
    _record, directory = _start(tmp_path, takes=1)
    engine = Designer()
    done = run_design(directory, engine=engine, validator=Checker((False,)), gpu=Gpu())
    assert len(done.takes) == MAX_TAKES == len(engine.designs)
    assert done.recommended is not None and not any(t.ok for t in done.takes)


def test_a_passing_take_means_no_extra_takes(tmp_path):
    _record, directory = _start(tmp_path, takes=2)
    engine = Designer()
    done = run_design(directory, engine=engine, validator=Checker((False, True)), gpu=Gpu())
    assert len(done.takes) == 2 and done.recommended == 2


def test_a_breeze_designed_voice_says_so(tmp_path):
    record = start_design(
        tmp_path / "data", name="Janitor", description="gruff", text=TEXT, takes=1,
        designer="breeze",
    )  # fmt: skip
    directory = design_dir(tmp_path / "data", record.design_id)
    run_design(directory, engine=BreezeDesigner(), validator=Checker(), gpu=Gpu())
    meta = keep_take(directory, 1, library=VoiceLibrary(tmp_path / "voices"), engine="breeze")
    assert meta.source == "breeze_design" and meta.engine == "breeze"
    assert meta.consent.attested_by == "Seiyuu voice design (Breeze TTS 2)"


# -- unfinished designs: list, resume, discard ---------------------------------------------------

FOR = {"book_id": "bk", "character_id": "kim", "name": "Kim Soleum"}


def _made(client, takes=3, **kw):
    """A design on disk (no job), as a cancelled run would leave it with ``takes=0``."""
    data_dir = client.app.state.settings.data_dir
    record = start_design(
        data_dir, **{"name": "Janitor", "description": "gruff", "text": TEXT, "takes": 3, **kw}
    )
    directory = design_dir(data_dir, record.design_id)
    if takes:
        run_design(directory, engine=Designer(), validator=Checker(), gpu=Gpu())
    return record.design_id, directory


def _edit(directory, **fields):
    path = directory / "design.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**raw, **fields}), encoding="utf-8")


def _listed(client):
    resp = client.get("/api/designs")
    assert resp.status_code == 200, resp.text
    return [d["design_id"] for d in resp.json()["designs"]]


def _live_job(client, design_id):
    """A queued job row the runner never sees."""
    return client.app.state.store.create(
        f"design:{design_id}", JobKind.DESIGN, params={"design_id": design_id}
    )


def _refused(resp):
    return resp.status_code, resp.json()["error"]["code"]


def test_api_a_design_remembers_who_it_is_for(client):
    body = {"name": "Kim", "description": "dry and calm", "takes": 1, "for_character": FOR}
    started = client.post("/api/designs", json=body).json()
    design = started["design"]
    assert design["for_character"] == FOR and design["incomplete"] is True
    assert design["live_job_id"] == started["job"]["job_id"]
    assert datetime.fromisoformat(design["created_at"]).utcoffset() == timedelta(0)
    _wait_terminal(client, started["job"]["job_id"])
    again = client.get(f"/api/designs/{design['design_id']}").json()
    assert again["live_job_id"] is None and again["incomplete"] is False
    assert again["for_character"] == FOR
    for bad in ({**FOR, "name": ""}, {**FOR, "name": "x" * 81}, {**FOR, "x": 1}, {"name": "Kim"}):
        assert client.post("/api/designs", json={**body, "for_character": bad}).status_code == 422


def test_api_lists_only_unfinished_designs_of_the_user_newest_first(client):
    assert _listed(client) == []
    first, first_dir = _made(client)
    second, second_dir = _made(client, takes=0)
    _edit(first_dir, created_at="2026-12-01T10:00:00Z")
    _edit(second_dir, created_at="2026-12-01T10:00:00.5Z")
    kept, kept_dir = _made(client)
    keep_take(kept_dir, 1, library=VoiceLibrary(client.app.state.settings.voices_dir))
    _made(client, origin="cast")
    old, old_dir = _made(client)
    raw = json.loads((old_dir / "design.json").read_text(encoding="utf-8"))
    for field in ("origin", "created_at", "for_character"):
        del raw[field]
    (old_dir / "design.json").write_text(json.dumps(raw), encoding="utf-8")
    _damaged, damaged_dir = _made(client)
    (damaged_dir / "design.json").write_text("{nope", encoding="utf-8")
    copied = damaged_dir.with_name("0123456789ab")  # copied by hand: its links would lie
    copied.mkdir()
    (copied / "design.json").write_bytes((first_dir / "design.json").read_bytes())
    (damaged_dir.parent / "stray.txt").write_text("x", encoding="utf-8")

    assert _listed(client) == [second, first]
    job = _live_job(client, second)
    designs = client.get("/api/designs").json()["designs"]
    assert [d["live_job_id"] for d in designs] == [job.job_id, None]
    assert [d["incomplete"] for d in designs] == [True, False]
    # an older record still opens, without what it never recorded
    older = client.get(f"/api/designs/{old}").json()
    assert older["created_at"] is None and older["for_character"] is None


def test_incomplete_is_what_a_rerun_would_still_make(tmp_path):
    record, directory = _start(tmp_path, takes=2)
    assert is_incomplete(record)
    run_design(directory, engine=Designer(), validator=Checker((False, True)), gpu=Gpu())
    assert not is_incomplete(load_record(directory))
    # both asked-for takes were flagged, and the run stopped before trying another
    flagged = load_record(directory)
    for take in flagged.takes:
        take.ok = False
    assert is_incomplete(flagged)
    flagged.takes = [flagged.takes[0].model_copy(update={"take": k + 1}) for k in range(MAX_TAKES)]
    assert not is_incomplete(flagged)


def test_api_resume_makes_only_the_missing_takes(client):
    design_id, directory = _made(client)
    record = load_record(directory)
    record.takes = record.takes[:1]
    (directory / "design.json").write_text(record.model_dump_json(), encoding="utf-8")

    resp = client.post(f"/api/designs/{design_id}/resume")
    assert resp.status_code == 202, resp.text
    body = resp.json()
    assert resp.headers["location"] == f"/api/designs/{design_id}"
    assert body["design"]["live_job_id"] == body["job"]["job_id"]
    assert body["job"]["kind"] == "design"
    job = _wait_terminal(client, body["job"]["job_id"])
    assert job.state is JobState.SUCCEEDED, job.error
    assert len(client.designer.designs) == 2
    design = client.get(f"/api/designs/{design_id}").json()
    assert [t["take"] for t in design["takes"]] == [1, 2, 3] and not design["incomplete"]

    assert _refused(client.post(f"/api/designs/{design_id}/resume")) == (409, "conflict")


def test_api_resume_refuses_while_a_job_is_live(client, monkeypatch):
    design_id, _directory = _made(client, takes=0)
    _live_job(client, design_id)
    url = f"/api/designs/{design_id}/resume"
    assert _refused(client.post(url)) == (409, "conflict")
    # two requests at once: looked up under the mutex a job is queued under, so there is no gap
    from seiyuu.api.routes import design as route

    held = []
    real = route._live_jobs

    def watched(*args):
        held.append(client.app.state.enqueue_mutex.locked())
        return real(*args)

    monkeypatch.setattr(route, "_live_jobs", watched)
    assert _refused(client.post(url)) == (409, "conflict") and held == [True]


def test_api_discard_an_unfinished_design(client):
    design_id, directory = _made(client)
    resp = client.delete(f"/api/designs/{design_id}")
    assert resp.status_code == 204 and resp.content == b""
    assert not directory.exists() and _listed(client) == []
    assert client.delete(f"/api/designs/{design_id}").status_code == 404
    assert client.get(f"/api/designs/{design_id}").status_code == 404


def test_api_discard_refusals(client):
    live, live_dir = _made(client, takes=0)
    _live_job(client, live)
    kept, kept_dir = _made(client)
    keep_take(kept_dir, 1, library=VoiceLibrary(client.app.state.settings.voices_dir))
    cast, cast_dir = _made(client, origin="cast")
    old, old_dir = _made(client)
    _edit(old_dir, origin=None)
    for design_id in (live, kept, cast, old):
        assert _refused(client.delete(f"/api/designs/{design_id}")) == (409, "conflict")
    assert all(d.is_dir() for d in (live_dir, kept_dir, cast_dir, old_dir))


def test_api_a_discarded_design_with_a_file_left_over_is_gone(client):
    design_id, directory = _made(client)
    (directory / "design.json").unlink()  # a take was open in a player when it was discarded
    assert client.get(f"/api/designs/{design_id}").status_code == 404
    assert client.post(f"/api/designs/{design_id}/resume").status_code == 404
    assert client.delete(f"/api/designs/{design_id}").status_code == 404
    assert _listed(client) == []


@pytest.mark.parametrize("bad", ["000000000000", "ABCDEF123456", "%2E%2E", "..%2Fvoices", "x"])
def test_api_resume_and_discard_unknown_ids_are_404(client, bad):
    _made(client)
    assert client.post(f"/api/designs/{bad}/resume").status_code == 404
    assert client.delete(f"/api/designs/{bad}").status_code == 404


def test_a_take_kept_while_later_ones_are_made_stays_kept(tmp_path):
    """The job holds the record for minutes; saving its next take must not undo a keep."""
    _record, directory = _start(tmp_path / "data")
    kept: list[str] = []

    class KeepsTheFirstMidRun(Checker):
        def validate(self, path, text):
            if self.calls == 1:  # take 1 is saved, take 2 is being checked
                meta = keep_take(directory, 1, library=VoiceLibrary(tmp_path / "voices"))
                kept.append(meta.voice_id)
            return super().validate(path, text)

    returned = run_design(directory, engine=Designer(), validator=KeepsTheFirstMidRun(), gpu=Gpu())

    assert load_record(directory).kept == {1: kept[0]}
    assert returned.kept == {1: kept[0]}
    assert [t.take for t in load_record(directory).takes] == [1, 2, 3]


def test_a_take_made_while_another_is_being_kept_is_not_lost(tmp_path):
    _record, directory = _start(tmp_path / "data")
    run_design(directory, engine=Designer(), validator=Checker(), gpu=Gpu())
    full = load_record(directory)
    save_record(directory, full.model_copy(update={"takes": full.takes[:1]}))

    class SlowLibrary(VoiceLibrary):
        def save(self, meta):
            save_record(directory, full)  # the job finishes takes 2 and 3 meanwhile
            return super().save(meta)

    meta = keep_take(directory, 1, library=SlowLibrary(tmp_path / "voices"))
    after = load_record(directory)
    assert [t.take for t in after.takes] == [1, 2, 3] and after.kept == {1: meta.voice_id}


def test_an_existing_record_is_only_saved_under_its_lock(tmp_path, monkeypatch):
    from seiyuu.services import voice_design as service

    _record, directory = _start(tmp_path / "data")
    held = []
    real = service.save_record

    def watched(*args):
        held.append(service._RECORD_LOCK.locked())
        real(*args)

    monkeypatch.setattr(service, "save_record", watched)
    run_design(directory, engine=Designer(), validator=Checker(), gpu=Gpu())
    keep_take(directory, 1, library=VoiceLibrary(tmp_path / "voices"))
    assert held == [True] * 4


def test_api_a_design_discarded_just_before_a_resume_is_queued_stays_gone(client, monkeypatch):
    from seiyuu.api.routes import design as route

    design_id, _directory = _made(client, takes=0)
    real = route.enqueue_job

    def after_a_discard(**kw):
        assert client.delete(f"/api/designs/{design_id}").status_code == 204
        return real(**kw)

    monkeypatch.setattr(route, "enqueue_job", after_a_discard)
    assert _refused(client.post(f"/api/designs/{design_id}/resume")) == (404, "not_found")
    assert client.app.state.store.list_jobs(book_id=f"design:{design_id}") == []


def test_api_a_discard_holds_both_locks_and_beats_a_file_in_use(client, monkeypatch):
    from seiyuu.api.routes import design as route

    design_id, directory = _made(client)
    held = []
    real = route.discard_design

    def watched(target):
        state = client.app.state
        held.append((state.enqueue_mutex.locked(), state.voices_mutex.locked()))
        real(target)

    monkeypatch.setattr(route, "discard_design", watched)
    monkeypatch.setattr("seiyuu.services.voice_design.shutil.rmtree", lambda *_a, **_k: None)
    assert client.delete(f"/api/designs/{design_id}").status_code == 204
    assert held == [(True, True)]
    assert (directory / "take1.wav").is_file()  # a player still had it open
    assert client.get(f"/api/designs/{design_id}").status_code == 404
    assert _listed(client) == []
