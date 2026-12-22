"""Clone drafts: a clone is heard first, then saved as a library voice or thrown away.

The engine is the real Breeze adapter over a fake worker, so its transcript check (the clip and
the words must still match what the voice binds) runs for drafts and for saved voices.
"""

import json
import os
import time

import pytest
from fastapi.testclient import TestClient

from seiyuu.api.main import create_app
from seiyuu.repository import JobKind, JobState
from seiyuu.services import ServiceError
from seiyuu.services.clone_draft import create_draft, purge_old_drafts, save_draft
from seiyuu.voices import VoiceLibrary, VoiceLibraryError
from seiyuu.voices.library import sha256_file
from test_api_m6b1 import make_settings
from test_breeze_engine import FakeTransport, _engine, _happy
from test_clone_transcript import _FakeAligner

WORDS = "It was a dark and stormy night."
DRAFTS = "/api/voices/clone/drafts"


@pytest.fixture
def client(tmp_path, monkeypatch):
    transport = FakeTransport(_happy)
    engine = _engine(tmp_path, lambda: transport)
    monkeypatch.setattr("seiyuu.services.clone_transcript.breeze_ready", lambda _cfg: True)
    monkeypatch.setattr("seiyuu.api.registry.get_engine", lambda _eid, **_kw: engine)
    monkeypatch.setattr("seiyuu.api.routes.voices.weights_cached", lambda _eid: True)
    app = create_app(settings=make_settings(tmp_path))
    with TestClient(app) as c:
        app.state.aligner = _FakeAligner(WORDS)
        c.app = app
        c.transport = transport
        c.voices = app.state.settings.voices_dir
        yield c


def _post(client, data=b"RIFF-fake-reference", **form):
    return client.post(
        DRAFTS,
        files={"file": ("ref.wav", data, "audio/wav")},
        data={"name": "Elena", "consent": "true", "attested_by": " Ann ", **form},
    )


def _draft(client, **form) -> str:
    resp = _post(client, **form)
    assert resp.status_code == 201, resp.text
    return resp.json()["draft_id"]


def _error(resp) -> tuple[int, str]:
    return resp.status_code, resp.json()["error"]["code"]


def _meta(client, draft_id) -> dict:
    path = client.voices / "_drafts" / draft_id / "meta.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _listed(client) -> list[str]:
    body = client.get("/api/voices").json()
    assert body["unreadable"] == []
    listed = [v["voice_id"] for v in body["voices"]]
    assert listed == [m.voice_id for m in VoiceLibrary(client.voices).list_voices()]
    return listed


# -- making one -----------------------------------------------------------------------------


def test_a_draft_is_a_consent_bound_clone_that_is_never_listed(client):
    resp = _post(client)
    assert resp.status_code == 201, resp.text
    draft = resp.json()
    assert draft == {
        "draft_id": draft["draft_id"],
        "name": "Elena",
        "engine": "breeze",
        "transcript": WORDS,
        "clone_note": "cloned from the clip and its transcript",
        "sample_url": None,
    }
    meta = _meta(client, draft["draft_id"])
    assert meta["voice_id"] == f"_drafts/{draft['draft_id']}"
    assert meta["consent"]["attested_by"] == "Ann"
    clip = client.voices / "_drafts" / draft["draft_id"] / "reference.wav"
    assert meta["consent"]["reference_sha256"] == sha256_file(clip)
    assert _listed(client) == []
    assert list((client.app.state.settings.data_dir / "uploads").iterdir()) == []


def test_a_draft_follows_the_default_engine_and_a_typed_transcript(client, monkeypatch):
    assert _post(client, transcript="Call me Elena.").json()["transcript"] == "Call me Elena."
    monkeypatch.setattr("seiyuu.services.clone_transcript.breeze_ready", lambda _cfg: False)
    client.app.state.aligner = _FakeAligner(WORDS, seconds=45.0)
    long = _post(client).json()  # Qwen has a mode without words
    assert long["engine"] == "qwen3tts" and long["transcript"] is None
    assert "45 s" in long["clone_note"]
    saved = client.post(f"{DRAFTS}/{long['draft_id']}/save", json={}).json()
    assert saved["engine"] == "qwen3tts" and saved["settings"] == {}


def test_draft_refusals_leave_nothing_behind(client):
    assert _error(_post(client, consent="false")) == (422, "invalid")
    assert _error(_post(client, attested_by="  ")) == (422, "invalid")
    assert _error(_post(client, name="   ")) == (422, "invalid")
    assert _post(client, name="x" * 81).status_code == 422
    assert _post(client, transcript="x" * 2001).status_code == 422
    assert _error(_post(client, data=b"")) == (422, "invalid")
    client.app.state.settings.max_upload_bytes = 4
    assert _error(_post(client)) == (413, "payload_too_large")
    client.app.state.settings.max_upload_bytes = 1000
    client.app.state.aligner = _FakeAligner("Plenty of words.", seconds=42.0)
    refused = _post(client)
    assert _error(refused) == (422, "invalid")
    assert "the clip is 42 s" in refused.json()["error"]["message"]
    assert not (client.voices / "_drafts").exists()


# -- hearing it -----------------------------------------------------------------------------


def test_hear_a_draft_then_save_it(client):
    draft_id = _draft(client)
    wav = f"{DRAFTS}/{draft_id}/sample.wav"
    assert _error(client.get(wav)) == (404, "not_found")  # not heard yet

    heard = client.post(f"{DRAFTS}/{draft_id}/sample", json={"text": "Hello there."})
    assert heard.status_code == 200, heard.text
    assert heard.json()["voice_id"] == draft_id
    assert heard.json()["audition_url"] == wav
    assert heard.json()["cost_usd"] == 0.0
    sample = client.get(wav)
    assert sample.status_code == 200 and sample.headers["content-type"] == "audio/wav"
    before = _meta(client, draft_id)

    resp = client.post(f"{DRAFTS}/{draft_id}/save", json={"name": " Elena Vance "})
    assert resp.status_code == 201, resp.text
    voice = resp.json()
    voice_id = voice["voice_id"]
    assert resp.headers["location"] == f"/api/voices/{voice_id}"
    assert voice_id.startswith("elena_vance_") and voice["name"] == "Elena Vance"
    assert voice["has_audition"] is True and voice["source"] == "user_upload"
    for same in ("consent", "seed", "engine", "settings", "consent_attested"):
        assert voice[same] == before[same]  # who agreed to what, and when, is unchanged
    assert client.get(f"/api/voices/{voice_id}/audition.wav").content == sample.content
    library = VoiceLibrary(client.voices)
    library.verify_consent(library.load(voice_id))
    assert _listed(client) == [voice_id]
    assert not (client.voices / "_drafts" / draft_id).exists()

    # Breeze's own check of the clip against its words passes for the saved voice too
    spoken = client.post(f"/api/voices/{voice_id}/audition", json={"text": "Hello again."})
    assert spoken.status_code == 200, spoken.text
    last = client.transport.requests[-1]
    assert last["ref_text"] == WORDS
    assert last["reference_wav"] == str(client.voices / voice_id / "reference.wav")

    assert _error(client.post(f"{DRAFTS}/{draft_id}/save", json={})) == (404, "not_found")
    assert _error(client.get(wav)) == (404, "not_found")


def test_a_draft_can_be_saved_unheard_under_its_own_name(client):
    draft_id = _draft(client)
    voice = client.post(f"{DRAFTS}/{draft_id}/save", json={}).json()
    assert voice["name"] == "Elena" and voice["has_audition"] is False


def test_a_sample_shares_the_audition_refusals(client):
    draft_id = _draft(client)
    url = f"{DRAFTS}/{draft_id}/sample"
    assert client.post(url, json={"text": "x" * 501}).status_code == 422
    client.app.state.store.create("bk", JobKind.ATTRIBUTE)
    assert _error(client.post(url, json={"text": "Hi."})) == (409, "gpu_busy")


def test_a_sample_of_a_changed_clip_is_refused(client):
    draft_id = _draft(client)
    (client.voices / "_drafts" / draft_id / "reference.wav").write_bytes(b"someone else")
    resp = client.post(f"{DRAFTS}/{draft_id}/sample", json={"text": "Hi."})
    assert _error(resp) == (409, "consent_invalid")


def test_a_draft_closed_while_it_is_being_spoken_does_not_come_back(client):
    draft_id = _draft(client)

    def closing(message):
        if message["cmd"] == "synthesize":
            assert client.delete(f"{DRAFTS}/{draft_id}").status_code == 204
        return _happy(message)

    client.transport._behavior = closing
    resp = client.post(f"{DRAFTS}/{draft_id}/sample", json={"text": "Hi."})
    assert _error(resp) == (404, "not_found")
    assert not (client.voices / "_drafts" / draft_id).exists()


# -- saving ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "content"), [("reference.wav", b"someone else"), ("reference.txt", b"Other words.")]
)
def test_a_draft_whose_files_changed_is_not_saved(client, name, content):
    draft_id = _draft(client)
    (client.voices / "_drafts" / draft_id / name).write_bytes(content)
    resp = client.post(f"{DRAFTS}/{draft_id}/save", json={})
    assert _error(resp) == (409, "consent_invalid")
    assert _listed(client) == []
    assert [d.name for d in client.voices.iterdir()] == ["_drafts"]  # no half-made voice


def test_save_refuses_a_bad_name(client):
    draft_id = _draft(client)
    url = f"{DRAFTS}/{draft_id}/save"
    for bad in ({"name": ""}, {"name": "   "}, {"name": "x" * 81}, {"voice_id": "mine"}):
        assert client.post(url, json=bad).status_code == 422
    assert client.post(url, json={"name": "Fine"}).status_code == 201


def test_a_save_never_lands_on_an_existing_voice(client, monkeypatch):
    draft_id = _draft(client)
    (client.voices / "elena_0000").mkdir()
    suffixes = iter(["0000", "0001"])
    monkeypatch.setattr("seiyuu.voices.library.secrets.token_hex", lambda _n: next(suffixes))
    meta = save_draft(client.voices, draft_id)
    assert meta.voice_id == "elena_0001"


def test_a_failed_copy_leaves_no_draft(tmp_path):
    with pytest.raises(OSError):
        create_draft(
            tmp_path, tmp_path / "missing.wav", name="x", engine="breeze", attested_by="Ann",
            transcript=WORDS,
        )  # fmt: skip
    assert list((tmp_path / "_drafts").iterdir()) == []


# -- letting go ------------------------------------------------------------------------------


def test_discard_is_repeatable(client):
    draft_id = _draft(client)
    assert client.delete(f"{DRAFTS}/{draft_id}").status_code == 204
    assert not (client.voices / "_drafts" / draft_id).exists()
    assert client.delete(f"{DRAFTS}/{draft_id}").status_code == 204


def test_old_drafts_are_purged_by_the_next_one(client, monkeypatch):
    old, recent, leftover = _draft(client), _draft(client), "0123456789ab"
    root = client.voices / "_drafts"
    (root / leftover).mkdir()  # its other files were in use when it was removed
    (root / leftover / "reference.wav").write_bytes(b"x")
    (root / "notes").mkdir()  # not a draft: not ours to delete
    day_ago = time.time() - 24 * 3600 - 60
    os.utime(root / old / "meta.json", (day_ago, day_ago))
    os.utime(root / leftover, (day_ago, day_ago))
    os.utime(root / "notes", (day_ago, day_ago))
    new = _draft(client)
    assert {d.name for d in root.iterdir()} == {recent, new, "notes"}


def test_a_purge_that_fails_never_fails_the_request(client, monkeypatch):
    old = _draft(client)
    day_ago = time.time() - 24 * 3600 - 60
    os.utime(client.voices / "_drafts" / old / "meta.json", (day_ago, day_ago))

    def stuck(_directory):
        raise PermissionError("in use")

    monkeypatch.setattr("seiyuu.services.clone_draft._remove", stuck)
    assert _post(client).status_code == 201


def test_purging_where_no_draft_was_ever_made_is_fine(tmp_path):
    purge_old_drafts(tmp_path / "nowhere")


# -- a draft is not a library voice ---------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        "0123456789a",  # too short
        "0123456789abc",
        "0123456789xy",
        "%2E%2E",
        "..%2F..%2Fbooks",
        "..%5C..%5Cbooks",
        "0123456789ab%0A",
        "_drafts",
    ],
)
def test_ids_that_are_not_drafts_are_404(client, bad):
    _draft(client)
    for method, path, body in (
        ("POST", f"{DRAFTS}/{bad}/sample", {"text": "Hi."}),
        ("GET", f"{DRAFTS}/{bad}/sample.wav", None),
        ("POST", f"{DRAFTS}/{bad}/save", {}),
        ("DELETE", f"{DRAFTS}/{bad}", None),
    ):
        resp = client.request(method, path, json=body)
        assert _error(resp) == (404, "not_found"), (method, path, resp.text)


def test_an_uppercase_id_does_not_reach_the_draft(client):
    draft_id = "abcdef123456"
    source = client.voices / "_drafts" / _draft(client)
    source.rename(source.with_name(draft_id))  # NTFS would open it under either case
    for method, path in (("POST", "/save"), ("DELETE", "")):
        resp = client.request(method, f"{DRAFTS}/{draft_id.upper()}{path}", json={})
        assert resp.status_code == 404
    assert source.with_name(draft_id).is_dir()


def test_unknown_drafts_are_404_but_already_discarded(client):
    gone = f"{DRAFTS}/0123456789ab"
    assert client.post(f"{gone}/sample", json={"text": "Hi."}).status_code == 404
    assert client.get(f"{gone}/sample.wav").status_code == 404
    assert client.post(f"{gone}/save", json={}).status_code == 404
    assert client.delete(gone).status_code == 204


def test_the_library_refuses_a_draft(client):
    voice_id = f"_drafts/{_draft(client)}"
    library = VoiceLibrary(client.voices)
    with pytest.raises(VoiceLibraryError, match="unsaved clone draft"):
        library.load(voice_id)
    # no library route takes one, however it is spelled
    for path in ("_drafts", voice_id, voice_id.replace("/", "%2F")):
        assert client.get(f"/api/voices/{path}").status_code in (404, 422)
        assert client.delete(f"/api/voices/{path}").status_code in (404, 405, 422)
        assert client.get(f"/api/voices/{path}/references").status_code in (404, 422)


def test_a_draft_without_consent_cannot_be_saved(client):
    draft_id = _draft(client)
    path = client.voices / "_drafts" / draft_id / "meta.json"
    path.write_text(json.dumps({**_meta(client, draft_id), "consent": None}), encoding="utf-8")
    with pytest.raises(ServiceError, match="no consent record"):
        save_draft(client.voices, draft_id)


def test_a_server_start_clears_old_drafts_and_leaves_recent_ones(tmp_path):
    root = make_settings(tmp_path).voices_dir / "_drafts"
    for draft_id, age in (("0123456789ab", 25 * 3600), ("ba9876543210", 3600)):
        (root / draft_id).mkdir(parents=True)
        (root / draft_id / "meta.json").write_text("{}", encoding="utf-8")
        made = time.time() - age
        os.utime(root / draft_id / "meta.json", (made, made))
    with TestClient(create_app(settings=make_settings(tmp_path))):
        assert [d.name for d in root.iterdir()] == ["ba9876543210"]


# -- promises other code leans on ----------------------------------------------------------------


@pytest.mark.parametrize("ending", ["save", "discard"])
def test_letting_go_while_the_engine_loads_never_restarts_it(client, ending):
    """The first sample waits about a minute for the model. A clip gone when the worker opens it
    would count as a broken worker: killed, and the whole model loaded again for nothing."""
    draft_id = _draft(client)
    clip = client.voices / "_drafts" / draft_id / "reference.wav"
    ended = []

    def worker(message):
        if message["cmd"] == "load" and not ended:
            if ending == "save":
                ended.append(client.post(f"{DRAFTS}/{draft_id}/save", json={}).status_code)
            else:
                ended.append(client.delete(f"{DRAFTS}/{draft_id}").status_code)
            # gone for everyone at once, though the clip is still being used
            assert client.post(f"{DRAFTS}/{draft_id}/save", json={}).status_code == 404
            purge_old_drafts(client.voices)
        if message["cmd"] == "synthesize" and not clip.is_file():
            return {"ok": False, "error": "FileNotFoundError"}
        return _happy(message)

    client.transport._behavior = worker
    resp = client.post(f"{DRAFTS}/{draft_id}/sample", json={"text": "Hi."})
    assert ended == [201 if ending == "save" else 204]
    assert _error(resp) == (404, "not_found")
    assert [m["cmd"] for m in client.transport.requests] == ["load", "synthesize"]
    assert not client.transport.closed  # still warm for the next sample
    assert not clip.parent.exists()  # and the clip did not outlive the sample
    assert len(_listed(client)) == (1 if ending == "save" else 0)


def test_a_refused_sample_leaves_the_draft_alone(client):
    draft_id = _draft(client)
    job = client.app.state.store.create("bk", JobKind.ATTRIBUTE)
    url = f"{DRAFTS}/{draft_id}/sample"
    assert _error(client.post(url, json={"text": "Hi."})) == (409, "gpu_busy")
    client.app.state.store.finish(job.job_id, JobState.CANCELED)
    assert client.post(url, json={"text": "Hi."}).status_code == 200


def test_old_drafts_also_go_on_a_visit_and_on_a_refused_clip(client):
    day_ago = time.time() - 24 * 3600 - 60
    root = client.voices / "_drafts"
    old = _draft(client)
    os.utime(root / old / "meta.json", (day_ago, day_ago))
    client.app.state.aligner = _FakeAligner("Plenty of words.", seconds=42.0)
    assert _post(client).status_code == 422
    assert list(root.iterdir()) == []
    client.app.state.aligner = _FakeAligner(WORDS)
    old, recent = _draft(client), _draft(client)
    os.utime(root / old / "meta.json", (day_ago, day_ago))
    assert _listed(client) == []
    assert [d.name for d in root.iterdir()] == [recent]


def test_consent_is_bound_to_the_copy_that_is_served(client, monkeypatch):
    """A copy that went wrong must never sit under a consent record made for something else."""
    import shutil

    draft_id = _draft(client)
    real = shutil.copyfile

    def damaged(src, dst, **kw):
        real(src, dst, **kw)
        with open(dst, "ab") as f:
            f.write(b"!")
        return dst

    monkeypatch.setattr("seiyuu.services.clone_draft.shutil.copyfile", damaged)
    refused = client.post(f"{DRAFTS}/{draft_id}/save", json={})
    assert _error(refused) == (409, "consent_invalid") and _listed(client) == []
    other = _draft(client)
    clip = client.voices / "_drafts" / other / "reference.wav"
    assert clip.read_bytes().endswith(b"!")
    assert _meta(client, other)["consent"]["reference_sha256"] == sha256_file(clip)


def test_a_draft_whose_files_are_in_use_is_gone_all_the_same(client, monkeypatch):
    draft_id = _draft(client)
    left = client.voices / "_drafts" / draft_id
    with monkeypatch.context() as m:  # Windows: a file open elsewhere can't be deleted
        m.setattr("seiyuu.services.clone_draft.shutil.rmtree", lambda *_a, **_k: None)
        assert client.delete(f"{DRAFTS}/{draft_id}").status_code == 204
        assert (left / "reference.wav").is_file()
        assert client.post(f"{DRAFTS}/{draft_id}/save", json={}).status_code == 404
        assert client.post(f"{DRAFTS}/{draft_id}/sample", json={"text": "Hi."}).status_code == 404
    assert _listed(client) == []
    assert not left.exists()  # the next visit finished the job, however recent


def test_drafts_change_only_under_the_voices_mutex(client, monkeypatch):
    from seiyuu.api.routes import voices as route
    from seiyuu.engines.audio import AudioFile

    held = {}

    def watch(owner, name):
        real = getattr(owner, name)

        def watched(*args, **kw):
            held[name] = client.app.state.voices_mutex.locked()
            return real(*args, **kw)

        monkeypatch.setattr(owner, name, watched)

    for name in ("create_draft", "purge_old_drafts", "save_draft", "discard_draft"):
        watch(route, name)
    watch(AudioFile, "save")
    first, second = _draft(client), _draft(client)
    assert client.post(f"{DRAFTS}/{first}/sample", json={"text": "Hi."}).status_code == 200
    assert client.post(f"{DRAFTS}/{first}/save", json={}).status_code == 201
    assert client.delete(f"{DRAFTS}/{second}").status_code == 204
    assert held == dict.fromkeys(
        ("create_draft", "purge_old_drafts", "save", "save_draft", "discard_draft"), True
    )
