"""Casting commands: the character→voice assignment and cross-book series voice links."""

from pathlib import Path

import click

from seiyuu.cli import main
from seiyuu.cli.common import _resolve_book_dir, _voices_dir_option


@main.command()
@click.argument("book_id")
@click.option(
    "--narrator",
    "narrator_voice_id",
    default=None,
    help="Narration voice id (default: auto preset).",
)
@click.option(
    "--thought",
    "thought_voice_id",
    default=None,
    help="Interior-thought voice id (default: speaker's own).",
)
@click.option(
    "--accent", default="a", show_default=True, help="Auto-draft accent for character voices."
)
@click.option(
    "--stage",
    type=click.Choice(["draft", "final"]),
    default="draft",
    show_default=True,
    help="Assignment stage (final typically maps characters to cloud voices via --map).",
)
@click.option(
    "--map",
    "maps",
    multiple=True,
    help="Override a character's voice: CHARACTER_ID=VOICE_ID (repeatable).",
)
@click.option(
    "--strategy",
    type=click.Choice(["hash", "smart"]),
    default="hash",
    show_default=True,
    help="Auto-caster: 'hash' (legacy per-character blend) or 'smart' (book-level, no two "
    "characters share a voice).",
)
@click.option(
    "--recast",
    is_flag=True,
    default=False,
    help="smart only: overwrite existing {char}_auto voices to apply the new cast "
    "(re-renders those voices' segments).",
)
@click.option(
    "--reset",
    is_flag=True,
    default=False,
    help="Rebuild from scratch, discarding the saved assignment's manual picks, narrator and "
    "thought voice (default: keep them; --map/--narrator/--thought still win).",
)
@click.option(
    "--use-llm",
    is_flag=True,
    default=False,
    help="smart only: run the opt-in Layer-2 LLM caster for per-character voice-trait "
    "preferences (biases the tie-breaker; distinctness stays guaranteed).",
)
@click.option(
    "--cast-provider",
    default=None,
    help="LLM caster provider: 'local' (free) or 'anthropic' (PAID). Default: settings.",
)
@click.option(
    "--confirm-paid",
    is_flag=True,
    default=False,
    help="Required to run the anthropic (paid) LLM caster.",
)
@click.option(
    "--books-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Where attributed books live (default: settings.books_dir).",
)
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Where assignments.json is written (default: settings.output_dir).",
)
@_voices_dir_option
def assign(
    book_id: str,
    narrator_voice_id: str | None,
    thought_voice_id: str | None,
    accent: str,
    stage: str,
    maps: tuple[str, ...],
    strategy: str,
    recast: bool,
    reset: bool,
    use_llm: bool,
    cast_provider: str | None,
    confirm_paid: bool,
    books_dir: Path | None,
    output_dir: Path | None,
    voices_dir: Path | None,
) -> None:
    """Build a character->voice assignment (auto-drafts locals; --map overrides, e.g. to cloud).

    Re-running keeps the saved assignment's manual picks, narrator and thought voice (only
    auto picks are re-drafted); --reset rebuilds from scratch."""
    from pydantic import ValidationError

    from seiyuu.attribute import ATTRIBUTION_NAME
    from seiyuu.gpu import GpuBusyError
    from seiyuu.services import (
        ServiceError,
        draft_assignment,
        load_existing_assignment,
        load_report,
        merge_existing_cast,
        save_assignment,
    )
    from seiyuu.services.cast_plan import note_saved_cast
    from seiyuu.services.llm_advisory import resolve_advisory, run_cast_hints
    from seiyuu.settings import get_settings
    from seiyuu.voices import AssignmentStage, VoiceLibrary

    cfg = get_settings()
    book_dir = _resolve_book_dir(
        books_dir or cfg.books_dir, book_id, ATTRIBUTION_NAME, "Run `seiyuu attribute` first."
    )
    overrides: dict[str, str] = {}
    for entry in maps:
        char_id, _, vid = entry.partition("=")
        if not vid:
            raise click.ClickException(f"bad --map {entry!r}; expected CHARACTER_ID=VOICE_ID")
        overrides[char_id] = vid
    lib = VoiceLibrary(voices_dir or cfg.voices_dir)
    out_dir = output_dir or cfg.output_dir
    try:
        report, edit_warnings = load_report(book_dir)
        existing = None
        if not reset:
            # report.book_id, NOT the CLI arg: `assign` accepts a book_id PREFIX, and the save
            # below goes to the full id — loading by the prefix would find nothing and the
            # save would silently overwrite every manual pick.
            try:
                existing = load_existing_assignment(out_dir, report.book_id)
            except (ValidationError, OSError, ValueError) as exc:
                raise click.ClickException(
                    f"corrupt assignment for {report.book_id!r} ({exc}); "
                    "fix it or re-run with --reset"
                ) from exc
        kept = merge_existing_cast(
            existing,
            report,
            lib,
            narrator_voice_id=narrator_voice_id,
            thought_voice_id=thought_voice_id,
            overrides=overrides,
        )
        # F4: opt-in LLM caster. Only meaningful on the smart path; the paid gate mirrors
        # attribution — anthropic needs --confirm-paid + the key, local is free-but-explicit.
        trait_hints = None
        if use_llm and strategy == "smart":
            resolved = resolve_advisory(cfg, cfg.cast_provider, cfg.cast_model, cast_provider)
            if resolved.is_paid:
                if not confirm_paid:
                    raise click.ClickException(
                        f"cast provider {resolved.provider_id!r} is a PAID Anthropic call; "
                        "re-run with --confirm-paid to approve the spend."
                    )
                if not cfg.anthropic_api_key:
                    raise click.ClickException(
                        "ANTHROPIC_API_KEY not set; required for the anthropic LLM caster"
                    )
            castable = [c for c in report.registry.characters if c.id not in kept.overrides]
            trait_hints = run_cast_hints(cfg, resolved, castable)
        elif use_llm:
            click.echo("--use-llm has no effect on the 'hash' strategy; ignoring.")
        assignment = draft_assignment(
            report,
            lib,
            narrator_voice_id=kept.narrator_voice_id,
            thought_voice_id=kept.thought_voice_id,
            accent=accent,
            default_preset=cfg.kokoro_default_voice,
            stage=AssignmentStage(stage),
            overrides=kept.overrides,
            strategy=strategy,
            recast=recast,
            trait_hints=trait_hints,
        )
    except (GpuBusyError, ServiceError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    for warning in edit_warnings:
        click.echo(f"edit overlay: {warning}")

    try:
        cast_before = load_existing_assignment(out_dir, report.book_id)  # also with --reset
    except (OSError, ValueError):
        cast_before = None  # damaged; --reset is how it gets repaired
    path = save_assignment(assignment, out_dir)
    note_saved_cast(out_dir, cast_before, assignment, lib)

    click.echo(f"stage: {assignment.stage.value}  narrator: {assignment.narrator_voice_id}")
    for char in report.registry.characters:
        click.echo(f"  {char.canonical_name} [{char.id}] -> {assignment.assignments[char.id]}")
    if assignment.thought_voice_id:
        click.echo(f"thoughts: {assignment.thought_voice_id}")
    click.echo(f"wrote: {path}")


@main.group()
def series() -> None:
    """Series / library voice consistency (data/series.json): reuse a character's voice across
    books in a series. Inheritance flows in as `assign --map` overrides — no render change."""


def _series_report_and_assignment(cfg, book_id: str):
    """(report, assignment) for a book contributing its cast to a series (create/save-cast)."""
    from seiyuu.attribute import ATTRIBUTION_NAME
    from seiyuu.services import load_assignment, load_report

    book_dir = _resolve_book_dir(
        cfg.books_dir, book_id, ATTRIBUTION_NAME, "Run `seiyuu attribute` first."
    )
    report, _warnings = load_report(book_dir)
    assignment = load_assignment(cfg.output_dir, report.book_id)
    return report, assignment


def _series_report(cfg, book_id: str):
    """Attributed report for a book inheriting from a series (suggest-links/overrides)."""
    from seiyuu.attribute import ATTRIBUTION_NAME
    from seiyuu.services import load_report

    book_dir = _resolve_book_dir(
        cfg.books_dir, book_id, ATTRIBUTION_NAME, "Run `seiyuu attribute` first."
    )
    report, _warnings = load_report(book_dir)
    return report


def _get_series_or_fail(registry, series_id: str):
    series_obj = registry.get(series_id)
    if series_obj is None:
        raise click.ClickException(f"series {series_id!r} not found")
    return series_obj


@series.command("create")
@click.argument("name")
@click.argument("book_id")
@click.option("--series-id", default=None, help="Explicit id (default: slug + hex).")
def series_create(name: str, book_id: str, series_id: str | None) -> None:
    """Create a series SEEDED from a book's cast (canonical_name -> voice_id)."""
    from seiyuu.services import ServiceError
    from seiyuu.settings import get_settings
    from seiyuu.voices import (
        Series,
        load_registry,
        make_series_id,
        save_registry,
        seed_voice_links,
    )

    cfg = get_settings()
    try:
        report, assignment = _series_report_and_assignment(cfg, book_id)
    except ServiceError as exc:
        raise click.ClickException(str(exc)) from exc
    registry = load_registry(cfg.data_dir)
    sid = series_id or make_series_id(name)
    if registry.get(sid) is not None:
        raise click.ClickException(f"series {sid!r} already exists")
    obj = Series(
        series_id=sid,
        name=name.strip(),
        book_ids=[report.book_id],
        voice_links=seed_voice_links(report, assignment),
    )
    registry.upsert(obj)
    save_registry(cfg.data_dir, registry)
    click.echo(f"created series {sid!r} ({obj.name}) with {len(obj.voice_links)} voice link(s)")


@series.command("list")
def series_list() -> None:
    """List every declared series."""
    from seiyuu.settings import get_settings
    from seiyuu.voices import load_registry

    registry = load_registry(get_settings().data_dir)
    if not registry.series:
        click.echo("(no series)")
        return
    for s in registry.series:
        click.echo(
            f"{s.series_id}  {s.name!r}  books={len(s.book_ids)}  links={len(s.voice_links)}"
        )


@series.command("show")
@click.argument("series_id")
def series_show(series_id: str) -> None:
    """Print a series' books and voice links."""
    from seiyuu.settings import get_settings
    from seiyuu.voices import load_registry

    registry = load_registry(get_settings().data_dir)
    s = _get_series_or_fail(registry, series_id)
    click.echo(f"{s.series_id}  {s.name!r}")
    click.echo(f"books: {', '.join(s.book_ids) or '(none)'}")
    if not s.voice_links:
        click.echo("links: (none)")
        return
    click.echo("links:")
    for key, vid in sorted(s.voice_links.items()):
        click.echo(f"  {key} -> {vid}")


@series.command("add-book")
@click.argument("series_id")
@click.argument("book_id")
def series_add_book(series_id: str, book_id: str) -> None:
    """Attach a book to the series (does NOT learn its cast — use save-cast for that)."""
    from seiyuu.repository import RepositoryError, resolve_book_id
    from seiyuu.settings import get_settings
    from seiyuu.voices import load_registry, save_registry

    cfg = get_settings()
    try:
        resolved = resolve_book_id(book_id, books_dir=cfg.books_dir, output_dir=cfg.output_dir)
    except RepositoryError as exc:
        raise click.ClickException(str(exc)) from exc
    registry = load_registry(cfg.data_dir)
    s = _get_series_or_fail(registry, series_id)
    if resolved not in s.book_ids:
        s.book_ids.append(resolved)
        registry.upsert(s)
        save_registry(cfg.data_dir, registry)
    click.echo(f"series {series_id!r} books: {', '.join(s.book_ids)}")


@series.command("remove-book")
@click.argument("series_id")
@click.argument("book_id")
@click.option("--prune", is_flag=True, help="Also drop links whose voice no longer exists.")
def series_remove_book(series_id: str, book_id: str, prune: bool) -> None:
    """Drop a book from the series' membership."""
    from seiyuu.settings import get_settings
    from seiyuu.voices import VoiceLibrary, load_registry, prune_dangling_links, save_registry

    cfg = get_settings()
    registry = load_registry(cfg.data_dir)
    s = _get_series_or_fail(registry, series_id)
    s.book_ids = [b for b in s.book_ids if b != book_id]
    pruned: list[str] = []
    if prune:
        pruned = prune_dangling_links(s, VoiceLibrary(cfg.voices_dir))
    registry.upsert(s)
    save_registry(cfg.data_dir, registry)
    extra = f", pruned {len(pruned)} dangling link(s)" if pruned else ""
    click.echo(f"series {series_id!r} books: {', '.join(s.book_ids) or '(none)'}{extra}")


@series.command("suggest-links")
@click.argument("series_id")
@click.argument("book_id")
def series_suggest_links(series_id: str, book_id: str) -> None:
    """Name-match a joining book's characters against the series' voice links (for review)."""
    from seiyuu.services import ServiceError
    from seiyuu.settings import get_settings
    from seiyuu.voices import VoiceLibrary, load_registry, suggest_links

    cfg = get_settings()
    registry = load_registry(cfg.data_dir)
    s = _get_series_or_fail(registry, series_id)
    try:
        report = _series_report(cfg, book_id)
    except ServiceError as exc:
        raise click.ClickException(str(exc)) from exc
    suggestions = suggest_links(report, s, VoiceLibrary(cfg.voices_dir))
    if not suggestions:
        click.echo("(no cross-book links suggested)")
        return
    for sug in suggestions:
        avail = "" if sug.voice_exists else "  [voice missing — will be skipped]"
        click.echo(f"{sug.character_id} ({sug.canonical_name}) -> {sug.voice_id}{avail}")


@series.command("overrides")
@click.argument("series_id")
@click.argument("book_id")
def series_overrides(series_id: str, book_id: str) -> None:
    """Print resolved inheritance as CHARACTER_ID=VOICE_ID lines (feed to `assign --map`)."""
    from seiyuu.services import ServiceError
    from seiyuu.settings import get_settings
    from seiyuu.voices import VoiceLibrary, load_registry, resolve_series_overrides

    cfg = get_settings()
    registry = load_registry(cfg.data_dir)
    s = _get_series_or_fail(registry, series_id)
    try:
        report = _series_report(cfg, book_id)
    except ServiceError as exc:
        raise click.ClickException(str(exc)) from exc
    overrides = resolve_series_overrides(report, s, VoiceLibrary(cfg.voices_dir))
    if not overrides:
        click.echo("(no inherited voices)")
        return
    for char_id, vid in sorted(overrides.items()):
        click.echo(f"{char_id}={vid}")


@series.command("save-cast")
@click.argument("series_id")
@click.argument("book_id")
def series_save_cast(series_id: str, book_id: str) -> None:
    """Explicit write-back: fold a book's cast into the series' voice links (last-write-wins)."""
    from seiyuu.services import ServiceError
    from seiyuu.settings import get_settings
    from seiyuu.voices import load_registry, save_cast_to_series, save_registry

    cfg = get_settings()
    registry = load_registry(cfg.data_dir)
    s = _get_series_or_fail(registry, series_id)
    try:
        report, assignment = _series_report_and_assignment(cfg, book_id)
    except ServiceError as exc:
        raise click.ClickException(str(exc)) from exc
    linked = save_cast_to_series(s, report, assignment)
    if report.book_id not in s.book_ids:
        s.book_ids.append(report.book_id)
    registry.upsert(s)
    save_registry(cfg.data_dir, registry)
    click.echo(f"saved {len(linked)} link(s) to series {series_id!r} ({len(s.voice_links)} total)")


@series.command("unlink")
@click.argument("series_id")
@click.argument("name")
def series_unlink(series_id: str, name: str) -> None:
    """Remove a character's voice link by NAME (case-insensitive)."""
    from seiyuu.settings import get_settings
    from seiyuu.voices import identity_key, load_registry, save_registry

    cfg = get_settings()
    registry = load_registry(cfg.data_dir)
    s = _get_series_or_fail(registry, series_id)
    removed = s.voice_links.pop(identity_key(name), None)
    registry.upsert(s)
    save_registry(cfg.data_dir, registry)
    click.echo(
        f"unlinked {name!r} ({removed})" if removed else f"no link for {name!r} in {series_id!r}"
    )


@main.command("describe-cast")
@click.argument("book_id")
def describe_cast(book_id: str) -> None:
    """Draft how every character should sound (Qwen-first casting, step 1 of 2).

    The local LLM writes a voice-only description per character, picks a sample line from
    their own lines, and flags characters that are the same person. Saved as
    output/BOOK/cast_plan.json for review; nothing is designed or assigned yet. Edited rows
    survive a re-run. Free with the local provider (GPU via Ollama, freed at the end).
    """
    from seiyuu.attribute import ATTRIBUTION_NAME
    from seiyuu.gpu import GpuBusyError
    from seiyuu.services import ServiceError
    from seiyuu.services.cast_plan import NARRATOR_ROW, run_describe_cast
    from seiyuu.settings import get_settings

    cfg = get_settings()
    if cfg.describe_provider == "anthropic":
        raise click.ClickException(
            "describe_provider=anthropic is a paid call; use the app (it asks to confirm the "
            "spend) or set DESCRIBE_PROVIDER=local"
        )
    book_dir = _resolve_book_dir(
        cfg.books_dir, book_id, ATTRIBUTION_NAME, "Run `seiyuu attribute` first."
    )
    try:
        plan = run_describe_cast(cfg, book_dir.name, progress=lambda m: click.echo(f"  {m}"))
    except (ServiceError, GpuBusyError) as exc:
        raise click.ClickException(str(exc)) from exc
    pov = "first person" if plan.first_person else "third person"
    click.echo(f"{plan.book_id}: {len(plan.rows)} characters, {pov} ({plan.model_id})")
    for row in [plan.narrator, *plan.rows]:
        sample = row.sample_lines[row.sample_index] if row.sample_lines else ""
        who = f"{row.name} [{row.character_id}]" if row.character_id != NARRATOR_ROW else "Narrator"
        meta = ", ".join(filter(None, [row.gender, row.age, f"{row.line_count} lines"]))
        click.echo(f"\n{who} ({meta})")
        if row.same_as:
            click.echo(f"  same voice as: {row.same_as}")
        click.echo(f"  voice: {row.description}")
        if sample:
            click.echo(f"  line:  {sample[:120]}")
    if plan.protagonist_suggestion:
        click.echo(f"\nnarrator could share the protagonist's voice: {plan.protagonist_suggestion}")
    for note in plan.notes:
        click.echo(f"note: {note}")


@main.command("design-cast")
@click.argument("book_id")
@click.option(
    "--redesign",
    is_flag=True,
    help="Also design again every voice that another engine designed (a cast made on Qwen "
    "after moving to Breeze), so the whole cast comes from one engine.",
)
def design_cast(book_id: str, redesign: bool) -> None:
    """Design every character's voice from the cast plan and assign them (step 2 of 2).

    Runs `seiyuu describe-cast` output through voice design on the GPU (Breeze TTS 2 where it
    is set up, otherwise Qwen3-TTS VoiceDesign): each row that designs its own voice gets its
    takes (2, or 1 for small parts), the best take is picked automatically (it said exactly
    its line, at a natural pace; more takes are made if none does) and becomes a library voice,
    and the book's assignment is updated. "Same voice as" rows share their target's voice;
    "keep current voice" rows are left alone. Resumable: rerun to continue.

    With --redesign the replaced voices stay in the library; only this book's casting moves.
    """
    from seiyuu.attribute import ATTRIBUTION_NAME
    from seiyuu.engines import get_engine, voices_dir_kwargs
    from seiyuu.engines.base import SynthesisError
    from seiyuu.gpu import GpuBusyError, get_gpu_manager
    from seiyuu.services import ServiceError
    from seiyuu.services.cast_design import designing_rows, run_design_cast
    from seiyuu.services.cast_plan import load_plan
    from seiyuu.services.voice_design import SOURCES, design_engine
    from seiyuu.settings import get_settings
    from seiyuu.validate import Validator
    from seiyuu.voices import VoiceLibrary

    cfg = get_settings()
    book_dir = _resolve_book_dir(
        cfg.books_dir, book_id, ATTRIBUTION_NAME, "Run `seiyuu attribute` first."
    )
    plan = load_plan(cfg.output_dir, book_dir.name)
    if plan is None:
        raise click.ClickException("no cast plan yet; run `seiyuu describe-cast` first")
    designer = design_engine(cfg)
    lib = VoiceLibrary(cfg.voices_dir)
    rows = [
        r
        for r in designing_rows(plan)
        if not (r.voice_id and lib.meta_path(r.voice_id).is_file())
        or (redesign and lib.load(r.voice_id).source != SOURCES[designer])
    ]
    takes = sum(r.takes for r in rows)
    click.echo(
        # measured on the 3080 Ti: ~5 s per take once VoiceDesign is loaded (~1 min to load)
        f"designing {len(rows)} voices, {takes} takes (~{takes * 5 // 60 + 1} min on the GPU, "
        "plus loading the model)"
    )
    engine = get_engine(designer, **voices_dir_kwargs(designer, cfg.voices_dir))
    validator = Validator(
        model_size=cfg.validation_model_size,
        device="cpu",
        compute_type="int8",
        min_ratio=cfg.validation_min_ratio,
    )
    try:
        plan, assignment = run_design_cast(
            cfg,
            book_dir.name,
            engine=engine,
            validator=validator,
            gpu=get_gpu_manager(),
            progress=lambda m: click.echo(f"  {m}"),
            redesign=redesign,
        )
    except (ServiceError, GpuBusyError, SynthesisError) as exc:
        raise click.ClickException(str(exc)) from exc
    for row in [plan.narrator, *plan.rows]:
        if row.keep_current:
            state = "kept its current voice"
        elif row.same_as:
            state = f"shares {row.same_as}'s voice"
        else:
            state = row.voice_id or "not designed"
        click.echo(f"  {row.name}: {state}")
    click.echo(f"narrator: {assignment.narrator_voice_id}; assignment saved")


@main.command("delivery")
@click.argument("book_id")
@click.option(
    "--on/--off",
    "enabled",
    default=None,
    help="Turn delivery direction on or off for this book (off = every line a plain clone).",
)
@click.option(
    "--inner-voice",
    default=None,
    help="Instruction for narration in a first-person book and for thoughts ('' = plain clone).",
)
@click.option(
    "--narration",
    default=None,
    help="Instruction for narration in a third-person book ('' = plain clone, the default).",
)
@click.option("--dialogue", default=None, help="Instruction for spoken lines ('' = plain clone).")
def delivery(
    book_id: str,
    enabled: bool | None,
    inner_voice: str | None,
    narration: str | None,
    dialogue: str | None,
) -> None:
    """Show or edit how a book's lines are delivered (Breeze voice direction).

    A Breeze voice takes a spoken-style instruction per line. The render picks it from the kind
    of line: the inner-voice text for narration in a first-person book and for thoughts, the
    narration text for third-person narration, the dialogue text for spoken lines. Chapter
    titles and voices on other engines are never directed. A book counts as first person when
    the narrator's voice is also a character's voice.

    With no option, prints the current settings. An edit is saved to output/BOOK/cast_plan.json
    and re-records the Breeze lines it directs on the next render (their cache key changes).
    Do not edit while a render of this book is running.
    """
    from pydantic import ValidationError

    from seiyuu.attribute import ATTRIBUTION_NAME
    from seiyuu.services import load_existing_assignment
    from seiyuu.services.assignment import assignment_path
    from seiyuu.services.cast_plan import apply_delivery, load_plan, plan_path, save_plan
    from seiyuu.settings import get_settings
    from seiyuu.voices.delivery import Delivery, DeliveryUpdate, narrator_shares_a_voice

    cfg = get_settings()
    book_dir = _resolve_book_dir(
        cfg.books_dir, book_id, ATTRIBUTION_NAME, "Run `seiyuu attribute` first."
    )
    book_id = book_dir.name
    given = {
        name: value
        for name, value in (
            ("enabled", enabled),
            ("inner_voice", inner_voice),
            ("narration", narration),
            ("dialogue", dialogue),
        )
        if value is not None
    }
    try:
        update = DeliveryUpdate(**given)
    except ValidationError as exc:
        raise click.ClickException(str(exc)) from exc
    try:  # bad JSON or a wrong shape (ValidationError), bad UTF-8 (ValueError), unreadable
        plan = load_plan(cfg.output_dir, book_id)
    except (ValueError, OSError) as exc:
        unreadable = plan_path(cfg.output_dir, book_id)
        raise click.ClickException(f"{unreadable} is unreadable: {exc}") from exc
    try:
        assignment = load_existing_assignment(cfg.output_dir, book_id)
    except (ValueError, OSError) as exc:
        unreadable = assignment_path(cfg.output_dir, book_id)
        raise click.ClickException(f"{unreadable} is unreadable: {exc}") from exc
    if given:
        if plan is None:
            raise click.ClickException(
                "no cast plan yet, and the delivery settings are kept in it; run "
                "`seiyuu describe-cast` first. Until then the book renders with the built-in "
                "texts, direction on."
            )
        edited = apply_delivery(plan, update)
        if edited.delivery == plan.delivery:
            click.echo("no change: the delivery direction already is what you asked for")
        else:
            plan = edited
            save_plan(cfg.output_dir, plan)
            click.echo("saved; the Breeze lines this directs are recorded again on the next render")
    current = plan.delivery if plan is not None else Delivery()
    if plan is None:
        click.echo("no cast plan yet: these are the built-in settings the book renders with")
    click.echo(f"delivery direction: {'on' if current.enabled else 'off'}")
    for label, text in (
        ("inner voice", current.inner_voice),
        ("narration", current.narration),
        ("dialogue", current.dialogue),
    ):
        click.echo(f"  {label}: {text or '(none: plain clone)'}")
    if assignment is None:
        click.echo("no voices assigned yet, so first person or not is unknown")
    elif narrator_shares_a_voice(assignment):
        click.echo(
            "first person: the narrator shares a character's voice, so narration uses the "
            "inner-voice text"
        )
    else:
        click.echo(
            "third person: the narrator has a voice of its own, so narration uses the "
            "narration text"
        )
