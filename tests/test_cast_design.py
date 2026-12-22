"""Qwen-first casting, step 2: design the cast from the plan, assign it, swap takes.

Fakes only: the describer LLM (test_cast_plan.FakeLLM), the VoiceDesign engine and the speech
check (test_voice_design.Designer / Checker / Gpu). The plan, the design records, the voice
library, the assignment file, the job runner and the routes are real.
"""

import time

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from seiyuu.api.main import create_app
from seiyuu.cli import main
from seiyuu.repository import JobKind, JobState
from seiyuu.services import ServiceError
from seiyuu.services.assignment import (
    assignment_path,
    load_existing_assignment,
    save_assignment,
)
from seiyuu.services.cast_design import (
    FILLER_LINE,
    design_prompt,
    design_text,
    designing_rows,
    keep_other_take,
    run_design_cast,
)
from seiyuu.services.cast_plan import (
    NARRATOR_ROW,
    PlanRow,
    RowUpdate,
    apply_updates,
    load_plan,
    note_saved_cast,
    run_describe_cast,
    save_plan,
)
from seiyuu.services.voice_design import design_dir, load_record, save_record
from seiyuu.services.voices import voice_references
from seiyuu.voices import AssignmentStage, VoiceAssignment, VoiceKind, VoiceLibrary, VoiceMeta
from test_api_m6b1 import make_settings
from test_cast_plan import BOOK, FakeLLM, _report, _write
from test_voice_design import Checker, Designer, Gpu


def _row(**kw):
    base = dict(character_id="a", name="A", description="A calm voice.")
    return PlanRow(**{**base, **kw})


# -- pure pieces ---------------------------------------------------------------------------------


def test_design_text_joins_short_lines_until_long_enough():
    lines = [
        "W-What are you…",
        "Get away from me right now.",
        "Please, I beg you, just leave me here and go.",
    ]
    row = _row(sample_lines=lines, sample_index=0)
    text = design_text(row)
    assert text.startswith("W-What are you…") and len(text.split()) >= 15
    one_long = _row(sample_lines=[" ".join(["word"] * 20), "next line here"], sample_index=0)
    assert design_text(one_long) == " ".join(["word"] * 20)  # already long enough
    wrap = _row(sample_lines=["one two three", "four five"], sample_index=1)
    # starts at the pick and wraps round; still under 15 words, so the neutral filler tops it up
    assert design_text(wrap) == f"four five one two three {FILLER_LINE}"
    with pytest.raises(ServiceError, match="no line"):
        design_text(_row(sample_lines=[]))


def test_design_text_never_runs_past_the_cap():
    row = _row(sample_lines=["short.", " ".join(["w"] * 45)], sample_index=0)
    # adding the 45-word line would make 46 words, so it is skipped (and the filler tops up)
    assert design_text(row) == f"short. {FILLER_LINE}"


def test_a_tiny_part_is_topped_up_to_a_usable_length():
    text = design_text(_row(sample_lines=["So that's why you pried open the wall?"]))
    assert text.startswith("So that's why") and len(text.split()) >= 15


def test_design_prompt_leads_with_age_and_gender():
    assert design_prompt(_row(age="young adult", gender="male")) == (
        "Young adult male voice. A calm voice."
    )
    assert design_prompt(_row(age="elderly")) == "Elderly voice. A calm voice."
    assert design_prompt(_row(gender="female")) == "Female voice. A calm voice."
    assert design_prompt(_row()) == "A calm voice."


def test_designing_rows_skip_shared_and_kept_voices_narrator_first(tmp_path):
    cfg = make_settings(tmp_path)
    _write(cfg, _report())
    plan = run_describe_cast(cfg, BOOK, provider=FakeLLM())  # new = same voice as kim
    assert [r.character_id for r in designing_rows(plan)] == [NARRATOR_ROW, "kim", "staff"]
    plan = apply_updates(
        plan,
        [
            RowUpdate(character_id="staff", keep_current=True),
            RowUpdate(character_id=NARRATOR_ROW, same_as="kim"),
        ],
    )
    assert [r.character_id for r in designing_rows(plan)] == ["kim"]


# -- the run --------------------------------------------------------------------------------------


@pytest.fixture
def described(tmp_path):
    cfg = make_settings(tmp_path)
    _write(cfg, _report())
    run_describe_cast(cfg, BOOK, provider=FakeLLM())
    return cfg


def test_design_cast_designs_keeps_and_assigns(described):
    cfg = described
    engine, gpu = Designer(), Gpu()
    messages: list[str] = []
    plan, assignment = run_design_cast(
        cfg, BOOK, engine=engine, validator=Checker(), gpu=gpu, progress=messages.append
    )
    rows = {r.character_id: r for r in plan.rows}
    # narrator 2 takes + kim 2 + staff 1 (under 5 lines); new shares kim's voice: none
    assert len(engine.designs) == 5
    kim_prompt = next(d for _t, d, _s in engine.designs if "dry, calm" in d)
    assert kim_prompt.startswith("Young adult male voice.")
    assert all(len(t.split()) >= 10 for t, _d, _s in engine.designs)
    assert gpu.freed == 1  # VoiceDesign held across rows, freed once at the end

    lib = VoiceLibrary(cfg.voices_dir)
    kim = lib.load(rows["kim"].voice_id)
    assert kim.kind is VoiceKind.CLONED and kim.engine == "qwen3tts"
    assert kim.tags == ["designed", BOOK]
    assert assignment.assignments["kim"] == rows["kim"].voice_id
    assert assignment.assignments["new"] == rows["kim"].voice_id  # same voice as Kim
    assert assignment.assignments["staff"] == rows["staff"].voice_id
    assert assignment.narrator_voice_id == plan.narrator.voice_id
    assert load_existing_assignment(cfg.output_dir, BOOK) == assignment
    assert load_plan(cfg.output_dir, BOOK) == plan
    assert "designing Kim Soleum (2 of 3)" in messages

    # resumable: nothing left to design, nothing changes
    again_engine = Designer()
    _plan2, again = run_design_cast(cfg, BOOK, engine=again_engine, validator=Checker(), gpu=Gpu())
    assert again_engine.designs == [] and again == assignment


def test_a_canceled_cast_keeps_finished_voices_and_resumes(described):
    cfg = described
    engine = Designer()
    calls = {"rows": 0}

    def cancel_on_second_row():
        calls["rows"] += 1
        if calls["rows"] == 4:  # row 1 check + its 2 takes, then row 2's check
            raise RuntimeError("canceled")

    with pytest.raises(RuntimeError, match="canceled"):
        run_design_cast(
            cfg,
            BOOK,
            engine=engine,
            validator=Checker(),
            gpu=Gpu(),
            check_cancel=cancel_on_second_row,
        )
    saved = load_plan(cfg.output_dir, BOOK)
    assert saved.narrator.voice_id is not None  # the first row finished and was saved
    assert load_existing_assignment(cfg.output_dir, BOOK) is None  # assigned only at the end

    rest = Designer()
    plan, assignment = run_design_cast(cfg, BOOK, engine=rest, validator=Checker(), gpu=Gpu())
    assert len(rest.designs) == 3  # kim 2 + staff 1; the narrator was not designed again
    assert assignment.narrator_voice_id == saved.narrator.voice_id


def test_keep_current_rows_and_a_shared_narrator(described):
    cfg = described
    lib = VoiceLibrary(cfg.voices_dir)
    lib.save(
        VoiceMeta(
            voice_id="my_pick",
            name="Mine",
            kind=VoiceKind.PRESET,
            engine="kokoro",
            preset_id="af_heart",
        )
    )
    save_assignment(
        VoiceAssignment(
            book_id=BOOK, narrator_voice_id="my_pick", assignments={"staff": "my_pick"}
        ),
        cfg.output_dir,
    )
    plan = _load(cfg)  # as the PUT route does
    plan = apply_updates(
        plan,
        [
            RowUpdate(character_id="staff", keep_current=True),
            RowUpdate(character_id=NARRATOR_ROW, same_as="kim"),
        ],
    )
    save_plan(cfg.output_dir, plan)
    engine = Designer()
    plan, assignment = run_design_cast(cfg, BOOK, engine=engine, validator=Checker(), gpu=Gpu())
    kim_voice = next(r.voice_id for r in plan.rows if r.character_id == "kim")
    assert len(engine.designs) == 2  # only Kim
    assert assignment.assignments["staff"] == "my_pick"  # kept
    assert assignment.narrator_voice_id == kim_voice  # the narrator speaks as Kim


def test_editing_a_designed_row_redesigns_only_that_row(described):
    cfg = described
    run_design_cast(cfg, BOOK, engine=Designer(), validator=Checker(), gpu=Gpu())
    plan = load_plan(cfg.output_dir, BOOK)
    old_staff = next(r.voice_id for r in plan.rows if r.character_id == "staff")
    plan = apply_updates(plan, [RowUpdate(character_id="staff", description="A sleepy clerk.")])
    staff = next(r for r in plan.rows if r.character_id == "staff")
    assert staff.design_id is None and staff.voice_id is None
    save_plan(cfg.output_dir, plan)
    engine = Designer()
    plan, assignment = run_design_cast(cfg, BOOK, engine=engine, validator=Checker(), gpu=Gpu())
    assert [d for _t, d, _s in engine.designs] == ["Adult female voice. A sleepy clerk."]
    assert assignment.assignments["staff"] != old_staff


def test_swap_a_row_to_another_take(described):
    cfg = described
    plan, _ = run_design_cast(cfg, BOOK, engine=Designer(), validator=Checker(), gpu=Gpu())
    first = next(r.voice_id for r in plan.rows if r.character_id == "kim")
    plan, assignment = keep_other_take(cfg, BOOK, "kim", 2)
    second = next(r.voice_id for r in plan.rows if r.character_id == "kim")
    assert second != first
    assert assignment.assignments["kim"] == assignment.assignments["new"] == second
    # back to take 1 reuses the voice it already became
    plan, assignment = keep_other_take(cfg, BOOK, "kim", 1)
    assert assignment.assignments["kim"] == first
    with pytest.raises(ServiceError):
        keep_other_take(cfg, BOOK, "kim", 9)
    with pytest.raises(ServiceError, match="no designed voice"):
        keep_other_take(cfg, BOOK, "new", 1)  # shares Kim's voice; designs nothing


# -- hand picks ----------------------------------------------------------------------------------


def _my_pick(cfg, voice_id="my_pick"):
    VoiceLibrary(cfg.voices_dir).save(
        VoiceMeta(
            voice_id=voice_id,
            name="Mine",
            kind=VoiceKind.PRESET,
            engine="kokoro",
            preset_id="af_heart",
        )
    )
    return voice_id


def _design(cfg, **kw):
    engine = Designer()
    plan, cast = run_design_cast(cfg, BOOK, engine=engine, validator=Checker(), gpu=Gpu(), **kw)
    return plan, cast, engine


def _recast(cfg, **changes):
    """What PUT /assignment does: save the cast, then mark the hand picks."""
    before = load_existing_assignment(cfg.output_dir, BOOK)
    narrator = changes.pop("narrator", before.narrator_voice_id)
    after = before.model_copy(
        update={"narrator_voice_id": narrator, "assignments": {**before.assignments, **changes}}
    )
    save_assignment(after, cfg.output_dir)
    note_saved_cast(cfg.output_dir, before, after, VoiceLibrary(cfg.voices_dir), by_user=True)


def _load(cfg):
    return load_plan(cfg.output_dir, BOOK, VoiceLibrary(cfg.voices_dir))


def _kept(cfg):
    plan = _load(cfg)
    return {r.character_id for r in [plan.narrator, *plan.rows] if r.keep_current}


def test_a_take_swap_leaves_everyone_elses_voice_alone(described):
    cfg = described
    _design(cfg)
    before = load_existing_assignment(cfg.output_dir, BOOK)
    pick = _my_pick(cfg)
    # saved without marking, as by an older version: the swap itself must not touch it
    save_assignment(
        before.model_copy(update={"assignments": {**before.assignments, "staff": pick}}),
        cfg.output_dir,
    )
    _, after = keep_other_take(cfg, BOOK, "kim", 2)
    assert after.assignments["staff"] == pick
    assert after.narrator_voice_id == before.narrator_voice_id
    assert after.assignments["kim"] == after.assignments["new"] != before.assignments["kim"]


def test_designing_keeps_a_voice_picked_by_hand(described):
    cfg = described
    _design(cfg)
    pick = _my_pick(cfg)
    _recast(cfg, staff=pick, narrator=pick)
    assert _kept(cfg) == {"staff", NARRATOR_ROW}
    plan = load_plan(cfg.output_dir, BOOK)
    kim = RowUpdate(character_id="kim", description="A gruff voice.")
    save_plan(cfg.output_dir, apply_updates(plan, [kim]))
    _, cast, engine = _design(cfg)
    assert len(engine.designs) == 2  # Kim only
    assert cast.assignments["staff"] == cast.narrator_voice_id == pick


def test_a_hand_pick_from_before_picks_were_marked_is_kept(described):
    cfg = described
    _design(cfg)
    before = load_existing_assignment(cfg.output_dir, BOOK)
    # a voice id that only looks like the caster's narrator_<preset>
    pick = _my_pick(cfg, "narrator_as_a_character_54e7")
    save_assignment(before.model_copy(update={"narrator_voice_id": pick}), cfg.output_dir)
    plan = load_plan(cfg.output_dir, BOOK)
    for row in [plan.narrator, *plan.rows]:
        row.keep_current = False
    save_plan(cfg.output_dir, plan.model_copy(update={"picks_marked": False}))
    assert _kept(cfg) == {NARRATOR_ROW}
    assert _design(cfg)[1].narrator_voice_id == pick


def test_a_fully_designed_cast_has_no_hand_picks(described):
    cfg = described
    share = RowUpdate(character_id=NARRATOR_ROW, same_as="kim")
    save_plan(cfg.output_dir, apply_updates(load_plan(cfg.output_dir, BOOK), [share]))
    _, cast, _ = _design(cfg)
    plan = load_plan(cfg.output_dir, BOOK)
    save_plan(cfg.output_dir, plan.model_copy(update={"picks_marked": False}))
    assert _kept(cfg) == set()
    assert _design(cfg)[1] == cast


def test_unticking_a_hand_pick_lasts_and_gives_the_designed_voice(described):
    cfg = described
    plan, designed, _ = _design(cfg)
    _recast(cfg, staff=_my_pick(cfg))
    assert _kept(cfg) == {"staff"}
    untick = RowUpdate(character_id="staff", keep_current=False)
    save_plan(cfg.output_dir, apply_updates(load_plan(cfg.output_dir, BOOK), [untick]))
    _recast(cfg)  # another save that changes nothing about them
    assert _kept(cfg) == set()
    assert _design(cfg)[1] == designed


def test_moving_back_to_the_designed_voice_unticks(described):
    cfg = described
    _, designed, _ = _design(cfg)
    _recast(cfg, staff=_my_pick(cfg))
    assert _kept(cfg) == {"staff"}
    _recast(cfg, staff=designed.assignments["staff"])
    assert _kept(cfg) == set()


def test_a_voice_picked_while_designing_is_kept(described):
    cfg = described
    _design(cfg)
    kim = RowUpdate(character_id="kim", description="A gruff voice.")
    save_plan(cfg.output_dir, apply_updates(load_plan(cfg.output_dir, BOOK), [kim]))
    pick = _my_pick(cfg)
    done = []

    def pick_midway():
        if not done:
            done.append(1)
            _recast(cfg, staff=pick)

    _, cast, _ = _design(cfg, check_cancel=pick_midway)
    assert cast.assignments["staff"] == pick and _kept(cfg) == {"staff"}


def test_a_voice_picked_as_the_designer_finishes_is_kept(described):
    cfg = described
    _design(cfg)
    kim = RowUpdate(character_id="kim", description="A gruff voice.")
    save_plan(cfg.output_dir, apply_updates(load_plan(cfg.output_dir, BOOK), [kim]))
    pick = _my_pick(cfg)
    gpu = Gpu()
    unload = gpu.free_all

    def pick_during_unload():  # after the last row was saved, before the cast is written
        unload()
        _recast(cfg, kim=pick)

    gpu.free_all = pick_during_unload
    _, cast = run_design_cast(cfg, BOOK, engine=Designer(), validator=Checker(), gpu=gpu)
    assert cast.assignments["kim"] == pick and _kept(cfg) == {"kim"}


def test_a_pick_taken_back_while_designing_leaves_no_tick(described):
    cfg = described
    _, before, _ = _design(cfg)
    rows = [
        RowUpdate(character_id="kim", description="A gruff voice."),
        RowUpdate(character_id=NARRATOR_ROW, description="A slow, low voice."),
    ]
    save_plan(cfg.output_dir, apply_updates(load_plan(cfg.output_dir, BOOK), rows))
    pick, calls = _my_pick(cfg), []

    def change_mind():
        calls.append(1)
        if len(calls) == 1:
            _recast(cfg, staff=pick)
        elif len(calls) == 4:  # the narrator's row is done and saved
            assert _kept(cfg) == {"staff"}
            _recast(cfg, staff=before.assignments["staff"])

    _design(cfg, check_cancel=change_mind)
    assert len(calls) >= 4 and _kept(cfg) == set()


def test_an_old_plan_with_an_edited_row_still_designs_it(described):
    cfg = described
    _, before, _ = _design(cfg)
    staff = RowUpdate(character_id="staff", description="A sleepy clerk.")
    plan = apply_updates(load_plan(cfg.output_dir, BOOK), [staff])
    save_plan(cfg.output_dir, plan.model_copy(update={"picks_marked": False}))
    assert _kept(cfg) == set()  # still cast with its earlier designed voice: not a pick
    _, cast, engine = _design(cfg)
    assert len(engine.designs) == 1
    assert cast.assignments["staff"] != before.assignments["staff"]


def test_choosing_the_quick_draft_voice_yourself_is_a_pick(described):
    cfg = described
    _design(cfg)
    auto = _my_pick(cfg, "staff_auto")
    _recast(cfg, staff=auto)
    assert _design(cfg)[1].assignments["staff"] == auto


def test_describing_a_cast_that_already_has_picks_marks_them(tmp_path):
    cfg = make_settings(tmp_path)
    _write(cfg, _report())
    pick = _my_pick(cfg)
    save_assignment(
        VoiceAssignment(
            book_id=BOOK,
            narrator_voice_id="narrator_af_heart",
            assignments={"kim": "kim_auto", "new": "new_auto", "staff": pick},
        ),
        cfg.output_dir,
    )
    run_describe_cast(cfg, BOOK, provider=FakeLLM())
    assert _kept(cfg) == {"staff"}
    run_describe_cast(cfg, BOOK, provider=FakeLLM())  # describing again keeps the tick
    assert _kept(cfg) == {"staff"}


def test_sharing_with_a_hand_picked_character_shares_the_pick(described):
    cfg = described
    _design(cfg)
    pick = _my_pick(cfg)
    _recast(cfg, kim=pick)
    assert _kept(cfg) == {"kim"}
    assert _design(cfg)[1].assignments["new"] == pick  # "same voice as Kim"


def test_design_cast_needs_a_plan(tmp_path):
    cfg = make_settings(tmp_path)
    with pytest.raises(ServiceError, match="describe the cast first"):
        run_design_cast(cfg, BOOK, engine=Designer(), validator=Checker(), gpu=Gpu())


# -- routes + CLI --------------------------------------------------------------------------


@pytest.fixture
def client(tmp_path, monkeypatch):
    designer = Designer()
    monkeypatch.setattr("seiyuu.api.registry.get_engine", lambda engine_id, **kw: designer)
    monkeypatch.setattr("seiyuu.validate.Validator", lambda **kw: Checker())
    cfg = make_settings(tmp_path)
    _write(cfg, _report())
    run_describe_cast(cfg, BOOK, provider=FakeLLM())
    app = create_app(settings=cfg)
    with TestClient(app) as c:
        c.app = app
        yield c


def _wait(client, job_id, timeout=15.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = client.app.state.store.get(job_id)
        if job.is_terminal:
            return job
        time.sleep(0.02)
    pytest.fail("design-cast job never finished")


def test_api_design_cast_then_swap_a_take(client):
    resp = client.post(f"/api/books/{BOOK}/cast-plan/design")
    assert resp.status_code == 202, resp.text
    assert resp.json()["kind"] == "design_cast"
    job = _wait(client, resp.json()["job_id"])
    assert job.state is JobState.SUCCEEDED, job.error

    plan = client.get(f"/api/books/{BOOK}/cast-plan").json()
    kim = next(r for r in plan["rows"] if r["character_id"] == "kim")
    assert kim["voice_id"] and kim["design_id"]
    design = client.get(f"/api/designs/{kim['design_id']}").json()
    assert [t["take"] for t in design["takes"]] == [1, 2]  # hear the takes via #47's routes

    swap = client.post(f"/api/books/{BOOK}/cast-plan/rows/kim/take", json={"take": 2})
    assert swap.status_code == 200, swap.text
    body = swap.json()
    new_kim = next(r for r in body["plan"]["rows"] if r["character_id"] == "kim")["voice_id"]
    assert new_kim != kim["voice_id"]
    assert body["assignment"]["assignments"]["new"] == new_kim
    bad = client.post(f"/api/books/{BOOK}/cast-plan/rows/kim/take", json={"take": 7})
    assert bad.status_code == 422


def test_api_saving_a_cast_marks_the_hand_picks(client):
    _wait(client, client.post(f"/api/books/{BOOK}/cast-plan/design").json()["job_id"])
    url = f"/api/books/{BOOK}/assignment"
    cast = client.get(url).json()
    body = {k: cast[k] for k in ("stage", "narrator_voice_id", "assignments", "thought_voice_id")}
    body["assignments"]["staff"] = cast["assignments"]["kim"]
    assert client.put(url, json=body).status_code == 200

    def kept():
        plan = client.get(f"/api/books/{BOOK}/cast-plan").json()
        return [r["character_id"] for r in plan["rows"] if r["keep_current"]]

    assert kept() == ["staff"]
    reset = client.post(f"{url}/draft", json={"strategy": "smart", "keep_existing": False})
    assert reset.status_code == 201, reset.text
    assert kept() == []


def test_api_design_cast_needs_a_plan(tmp_path, monkeypatch):
    cfg = make_settings(tmp_path)
    _write(cfg, _report())
    with TestClient(create_app(settings=cfg)) as c:
        assert c.post(f"/api/books/{BOOK}/cast-plan/design").status_code == 404
        assert c.post("/api/books/nope/cast-plan/design").status_code == 404


def test_cli_design_cast(tmp_path, monkeypatch):
    monkeypatch.setattr("seiyuu.engines.get_engine", lambda engine_id, **kw: Designer())
    monkeypatch.setattr("seiyuu.validate.Validator", lambda **kw: Checker())
    dirs = {
        "BOOKS_DIR": "books",
        "OUTPUT_DIR": "output",
        "DATA_DIR": "data",
        "VOICES_DIR": "voices",
    }
    for var, sub in dirs.items():
        monkeypatch.setenv(var, str(tmp_path / sub))
    from seiyuu.settings import get_settings

    get_settings.cache_clear()
    try:
        cfg = get_settings()
        _write(cfg, _report())
        run_describe_cast(cfg, BOOK, provider=FakeLLM())
        result = CliRunner().invoke(main, ["design-cast", BOOK])
    finally:
        get_settings.cache_clear()
    assert result.exit_code == 0, result.output
    assert "designing 3 voices, 5 takes" in result.output
    assert "New Employee: shares kim's voice" in result.output
    assert "assignment saved" in result.output


def test_a_plan_edit_is_refused_while_the_cast_is_being_designed(client):
    """Design-cast loads the plan once and saves it after every row, so an edit accepted
    meanwhile would be written over; and the delivery block is what the render reads."""
    from seiyuu.repository import JobKind

    store = client.app.state.store
    job = store.create(book_id=BOOK, kind=JobKind.DESIGN_CAST, params={})
    url = f"/api/books/{BOOK}/cast-plan"
    before = client.get(url).json()
    for body in (
        {"delivery": {"enabled": False}},
        {"updates": [{"character_id": "staff", "description": "A tired night clerk."}]},
    ):
        resp = client.put(url, json=body)
        assert resp.status_code == 409, resp.text
        assert resp.json()["error"]["code"] == "conflict"
    assert client.get(url).json() == before
    store.request_cancel(job.job_id)  # never enqueued: canceled on the spot
    assert client.put(url, json={"delivery": {"enabled": False}}).status_code == 200


def test_designed_voices_clone_on_breeze_where_it_is_set_up(described, monkeypatch):
    monkeypatch.setattr("seiyuu.services.clone_transcript.breeze_ready", lambda _cfg: True)
    cfg = described
    plan, assignment = run_design_cast(cfg, BOOK, engine=Designer(), validator=Checker(), gpu=Gpu())
    lib = VoiceLibrary(cfg.voices_dir)
    designed = [r.voice_id for r in [plan.narrator, *plan.rows] if r.same_as is None]
    # Qwen designed the takes; the kept voices clone on Breeze
    assert {lib.load(v).engine for v in designed} == {"breeze"}
    assert assignment.narrator_voice_id == plan.narrator.voice_id
    kim = lib.load(next(r for r in plan.rows if r.character_id == "kim").voice_id)
    assert list(kim.settings) == ["breeze"] and kim.source == "qwen_design"


def test_redesign_moves_a_qwen_designed_cast_to_the_breeze_designer(described, monkeypatch):
    """A cast designed on Qwen is designed again by Breeze in one run; the old voices stay in the
    library, voices Breeze already made are kept, and a rerun has nothing left to do."""
    from test_voice_design import BreezeDesigner

    monkeypatch.setattr("seiyuu.services.clone_transcript.breeze_ready", lambda _cfg: True)
    cfg = described
    lib = VoiceLibrary(cfg.voices_dir)
    old_plan, old_cast = run_design_cast(
        cfg, BOOK, engine=Designer(), validator=Checker(), gpu=Gpu()
    )
    old = {r.character_id: r.voice_id for r in [old_plan.narrator, *old_plan.rows]}
    assert {lib.load(v).source for v in old.values() if v} == {"qwen_design"}

    # without --redesign nothing is designed: every row already has a voice
    idle = BreezeDesigner()
    run_design_cast(cfg, BOOK, engine=idle, validator=Checker(), gpu=Gpu())
    assert idle.designs == []

    breeze = BreezeDesigner()
    plan, cast = run_design_cast(
        cfg, BOOK, engine=breeze, validator=Checker(), gpu=Gpu(), redesign=True
    )
    assert len(breeze.designs) == 5  # narrator 2 + kim 2 + staff 1, as the first time
    new = {r.character_id: r.voice_id for r in [plan.narrator, *plan.rows]}
    designed = [r for r in [plan.narrator, *plan.rows] if r.same_as is None]
    assert all(new[r.character_id] != old[r.character_id] for r in designed)
    assert {lib.load(r.voice_id).source for r in designed} == {"breeze_design"}
    assert {lib.load(r.voice_id).engine for r in designed} == {"breeze"}
    assert cast.narrator_voice_id == plan.narrator.voice_id != old_cast.narrator_voice_id
    assert all(lib.meta_path(v).is_file() for v in old.values() if v)  # nothing was deleted

    again = BreezeDesigner()
    run_design_cast(cfg, BOOK, engine=again, validator=Checker(), gpu=Gpu(), redesign=True)
    assert again.designs == []  # its own voices are kept: resumable, never a loop


def test_a_redesign_that_cannot_start_leaves_the_cast_linked(described, monkeypatch):
    """--redesign with the GPU held by another process designs nothing. It must not unlink the
    rows either: the cast keeps its voices AND its "hear takes" links, and a plain design-cast
    afterwards still has nothing to do."""
    from seiyuu.gpu import GpuBusyError
    from test_voice_design import BreezeDesigner

    monkeypatch.setattr("seiyuu.services.clone_transcript.breeze_ready", lambda _cfg: True)
    cfg = described
    run_design_cast(cfg, BOOK, engine=Designer(), validator=Checker(), gpu=Gpu())
    before = load_plan(cfg.output_dir, BOOK)

    class Busy(Gpu):
        def acquire(self, engine, label):
            raise GpuBusyError("another seiyuu process holds the GPU")

    with pytest.raises(GpuBusyError):
        run_design_cast(
            cfg, BOOK, engine=BreezeDesigner(), validator=Checker(), gpu=Busy(), redesign=True
        )
    after = load_plan(cfg.output_dir, BOOK)
    linked = lambda p: [(r.character_id, r.voice_id) for r in [p.narrator, *p.rows]]  # noqa: E731
    # only the row whose turn had come let go of its old voice; the rest are untouched
    assert linked(after)[1:] == linked(before)[1:]
    assert [r.design_id for r in after.rows] == [r.design_id for r in before.rows]
    idle = Designer()
    run_design_cast(cfg, BOOK, engine=idle, validator=Checker(), gpu=Gpu())
    assert len(idle.designs) == 2  # just the one interrupted row (its 2 takes), not the cast


def test_a_cancelled_redesign_resumes_the_half_made_design(described, monkeypatch):
    from test_voice_design import BreezeDesigner

    monkeypatch.setattr("seiyuu.services.clone_transcript.breeze_ready", lambda _cfg: True)
    cfg = described
    run_design_cast(cfg, BOOK, engine=Designer(), validator=Checker(), gpu=Gpu())
    calls = {"n": 0}

    def cancel_after_first_take():
        calls["n"] += 1
        if calls["n"] == 3:  # the row's check, take 1's check, then take 2's
            raise RuntimeError("canceled")

    first = BreezeDesigner()
    with pytest.raises(RuntimeError, match="canceled"):
        run_design_cast(
            cfg, BOOK, engine=first, validator=Checker(), gpu=Gpu(), redesign=True,
            check_cancel=cancel_after_first_take,
        )  # fmt: skip
    assert len(first.designs) == 1
    half = load_plan(cfg.output_dir, BOOK).narrator.design_id
    rest = BreezeDesigner()
    plan, _cast = run_design_cast(
        cfg, BOOK, engine=rest, validator=Checker(), gpu=Gpu(), redesign=True
    )
    assert plan.narrator.design_id == half  # the same design, finished
    assert len(rest.designs) == 4  # 5 takes in all, 1 already made


# -- casting one character (the New voice window) ----------------------------------------------

CAST_ONE = f"/api/books/{BOOK}/assignment/cast"


def _refused(resp):
    return resp.status_code, resp.json()["error"]["code"]


@pytest.fixture
def cast_client(client):
    """The designed cast, saved long ago as final, and a voice of the user's own."""
    _wait(client, client.post(f"/api/books/{BOOK}/cast-plan/design").json()["job_id"])
    client.cfg = client.app.state.settings
    pick = _my_pick(client.cfg)
    cast = load_existing_assignment(client.cfg.output_dir, BOOK)
    save_assignment(
        cast.model_copy(
            update={
                "stage": AssignmentStage.FINAL,
                "created_at": "2026-01-02",
                "thought_voice_id": pick,
                # merged away since: not in the registry any more, and none of our business
                "assignments": {**cast.assignments, "old_name": pick},
            }
        ),
        client.cfg.output_dir,
    )
    return client


@pytest.mark.parametrize("character", ["kim", NARRATOR_ROW])
def test_api_cast_one_character_and_nobody_else(cast_client, character):
    client, cfg = cast_client, cast_client.cfg
    path = assignment_path(cfg.output_dir, BOOK)
    before = path.read_text(encoding="utf-8")
    was = load_existing_assignment(cfg.output_dir, BOOK)
    old = was.narrator_voice_id if character == NARRATOR_ROW else was.assignments[character]
    line = "narrator_voice_id" if character == NARRATOR_ROW else character

    resp = client.post(CAST_ONE, json={"character_id": character, "voice_id": "my_pick"})
    assert resp.status_code == 200, resp.text

    # exactly that one line of the file changed
    after = path.read_text(encoding="utf-8")
    assert f'"{line}": "{old}"' in before
    assert after == before.replace(f'"{line}": "{old}"', f'"{line}": "my_pick"')
    assert resp.json() == client.get(f"/api/books/{BOOK}/assignment").json()
    assert _kept(cfg) == {character}  # a hand pick: designing the cast again leaves it alone
    again = _design(cfg)[1]
    now = again.narrator_voice_id if character == NARRATOR_ROW else again.assignments[character]
    assert now == "my_pick"


def test_api_cast_one_refusals(cast_client):
    client, cfg = cast_client, cast_client.cfg
    path = assignment_path(cfg.output_dir, BOOK)
    before = path.read_bytes()

    def cast(book=BOOK, **body):
        body = {"character_id": "kim", "voice_id": "my_pick", **body}
        return client.post(f"/api/books/{book}/assignment/cast", json=body)

    assert _refused(cast(book="nope")) == (404, "not_found")
    (cfg.books_dir / "raw").mkdir()
    (cfg.books_dir / "raw" / "normalized.json").write_text("{}", encoding="utf-8")
    assert _refused(cast(book="raw")) == (404, "not_found")  # not attributed
    assert _refused(cast(character_id="nobody")) == (422, "unknown_character")
    assert _refused(cast(voice_id="nobody")) == (422, "invalid")
    assert _refused(cast(voice_id="../voices/my_pick")) == (422, "invalid")
    assert cast(voice_id="").status_code == 422
    assert cast(extra=1).status_code == 422
    client.app.state.store.create(BOOK, JobKind.RENDER)
    assert _refused(cast()) == (409, "render_active")
    assert path.read_bytes() == before


def test_api_cast_one_needs_a_readable_saved_cast(client):
    cfg = client.app.state.settings
    body = {"character_id": "kim", "voice_id": _my_pick(cfg)}
    assert _refused(client.post(CAST_ONE, json=body)) == (409, "not_cast")
    path = assignment_path(cfg.output_dir, BOOK)
    path.write_text("{nope", encoding="utf-8")
    assert _refused(client.post(CAST_ONE, json=body)) == (500, "corrupt_artifact")
    assert path.read_text(encoding="utf-8") == "{nope"


def test_api_an_unsaved_clone_draft_is_never_cast(cast_client, tmp_path):
    from seiyuu.services.clone_draft import create_draft

    client, cfg = cast_client, cast_client.cfg
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"RIFF-clip")
    draft_id, _meta = create_draft(
        cfg.voices_dir, clip, name="x", engine="breeze", attested_by="Ann", transcript="Hi."
    )
    draft = f"_drafts/{draft_id}"
    before = assignment_path(cfg.output_dir, BOOK).read_bytes()
    one = client.post(CAST_ONE, json={"character_id": "kim", "voice_id": draft})
    assert _refused(one) == (422, "invalid")
    url = f"/api/books/{BOOK}/assignment"
    cast = client.get(url).json()
    body = {k: cast[k] for k in ("stage", "narrator_voice_id", "assignments", "thought_voice_id")}
    assert _refused(client.put(url, json={**body, "narrator_voice_id": draft})) == (422, "invalid")
    for picks in ({"narrator_voice_id": draft}, {"overrides": {"kim": draft}}):
        for route in ("draft", "suggest"):
            assert _refused(client.post(f"{url}/{route}", json=picks)) == (422, "invalid")
    assert assignment_path(cfg.output_dir, BOOK).read_bytes() == before
    assert voice_references(draft, cfg.output_dir) == []
    assert voice_references("my_pick", cfg.output_dir) != []  # the scan does read this cast


def test_api_cast_made_designs_are_never_listed(cast_client):
    client = cast_client
    plan = client.get(f"/api/books/{BOOK}/cast-plan").json()
    made = plan["narrator"]["design_id"]
    directory = design_dir(client.cfg.data_dir, made)
    record = load_record(directory)
    assert record.origin == "cast"
    save_record(directory, record.model_copy(update={"kept": {}}))  # as a cancelled run leaves it
    assert client.get("/api/designs").json() == {"designs": []}
    assert _refused(client.delete(f"/api/designs/{made}")) == (409, "conflict")


def test_api_cast_one_saves_under_both_locks(cast_client, monkeypatch):
    import threading

    from seiyuu.api.routes import review as route

    held = []
    real = route.save_assignment

    def watched(*args):
        # CAST_LOCK lets its own thread in again, so another thread has to be the one to ask
        free = []

        def ask():
            free.append(route.CAST_LOCK.acquire(blocking=False))
            if free[0]:
                route.CAST_LOCK.release()

        asks = threading.Thread(target=ask)
        asks.start()
        asks.join()
        held.append((cast_client.app.state.voices_mutex.locked(), free == [False]))
        return real(*args)

    monkeypatch.setattr(route, "save_assignment", watched)
    resp = cast_client.post(CAST_ONE, json={"character_id": "kim", "voice_id": "my_pick"})
    assert resp.status_code == 200 and held == [(True, True)]


def test_api_casting_the_quick_draft_voice_by_hand_is_a_pick(cast_client):
    client, cfg = cast_client, cast_client.cfg
    library = VoiceLibrary(cfg.voices_dir)
    auto = library.load("my_pick").model_copy(update={"voice_id": "kim_auto"})
    library.save(auto)
    resp = client.post(CAST_ONE, json={"character_id": "kim", "voice_id": "kim_auto"})
    assert resp.status_code == 200 and _kept(cfg) == {"kim"}
