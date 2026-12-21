"""``bitig case [new|open|list|status|fork|sign]`` — manage Forensic Lab Cases.

Each subcommand is a thin wrapper over ``bitig.cases``. See
``design/forensic-lab.md`` §7 step 3 for where this sits in the build
sequence; the GUI step 4 will share the same ``bitig.cases`` API, so any
behaviour exposed here also lives in the GUI.
"""

from __future__ import annotations

from pathlib import Path
from typing import NoReturn

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from bitig.cases import (
    DEFAULT_CASES_DIR,
    Case,
    CaseError,
    _validate_case_id,
    fork_case,
    scan_cases,
)
from bitig.recipes import RECIPES
from bitig.signatures import SIGNATURE_PLUGINS, get_signature_plugin

console = Console()

case_app = typer.Typer(
    name="case",
    help="Manage Forensic Lab Cases (evidence, recipe, runs, signed report).",
    no_args_is_help=True,
)


def _esc(value: object) -> str:
    """Text for a markup string: titles, names and paths may contain ``[...]``.

    Unpaired surrogates (possible in a tampered JSON file) cannot be printed.
    """
    return escape(str(value).encode("utf-8", "backslashreplace").decode("utf-8"))


def _resolve_case(cases_dir: Path, case_id: str) -> Case:
    """Load ``<cases_dir>/<case_id>`` or exit with a helpful message."""
    try:
        _validate_case_id(case_id)  # reject traversal ids before building the path (P1.3)
        return Case.load(cases_dir / case_id)
    except CaseError as exc:
        console.print(f"[red]error:[/red] {_esc(exc)}")
        raise typer.Exit(code=1) from exc
    except (KeyError, TypeError, ValueError, OSError) as exc:
        _exit_unreadable(case_id, exc)


def _exit_unreadable(case_id: str, exc: Exception) -> NoReturn:
    console.print(
        f"[red]error:[/red] unreadable case {_esc(case_id)}: {type(exc).__name__}: {_esc(exc)}"
    )
    raise typer.Exit(code=1) from exc


# ---------------------------------------------------------------------------
# new
# ---------------------------------------------------------------------------


@case_app.command("new")
def case_new(
    id: str = typer.Argument(..., help="Case slug (used as directory name)."),
    title: str = typer.Option(..., "--title", help="Human-readable case title."),
    examiner: str = typer.Option(
        ..., "--examiner", help="Examiner name (recorded on the signed report)."
    ),
    recipe: str = typer.Option(
        "imposters_lr",
        "--recipe",
        help=f"Recipe id. One of: {', '.join(sorted(RECIPES))}, or 'custom'.",
    ),
    cases_dir: Path = typer.Option(  # noqa: B008
        DEFAULT_CASES_DIR,
        "--cases-dir",
        help="Root directory holding all cases (default: ~/.bitig/cases/).",
    ),
) -> None:
    """Create a new Case directory under --cases-dir."""
    try:
        case = Case.create(
            cases_dir,
            id=id,
            title=title,
            examiner=examiner,
            recipe=recipe,
        )
    except (CaseError, KeyError, ValueError) as exc:
        console.print(f"[red]error:[/red] {_esc(exc)}")
        raise typer.Exit(code=1) from exc

    console.print(
        f"[green]created case[/green] {_esc(case.record.id)} "
        f"([cyan]{_esc(case.record.mode)}[/cyan] / recipe={_esc(case.record.recipe)}) at {_esc(case.root)}"
    )
    console.print("  next:")
    console.print(f"    bitig case status {_esc(case.record.id)}")
    console.print("  register evidence (only registered files are analysed and sealed):")
    console.print(f"    bitig case add-evidence {_esc(case.record.id)} <files…> --role questioned")
    console.print(
        f"    bitig case add-evidence {_esc(case.record.id)} <files…> --role known --author <name>"
    )
    console.print(f"  resolved study config: {_esc(case.study_yaml_path)}")


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------


@case_app.command("list")
def case_list(
    cases_dir: Path = typer.Option(  # noqa: B008
        DEFAULT_CASES_DIR, "--cases-dir", help="Cases root (default: ~/.bitig/cases/)."
    ),
) -> None:
    """List every Case under --cases-dir in a table."""
    cases, problems = scan_cases(cases_dir)
    for path, reason in problems:
        console.print(f"[red]unreadable case[/red] {_esc(path.name)}: {_esc(reason)}")
    if not cases:
        console.print(f"[yellow]no cases found under[/yellow] {_esc(cases_dir)}")
        return

    table = Table(title=f"Cases under {_esc(cases_dir)}")
    table.add_column("id", style="bold")
    table.add_column("mode")
    table.add_column("recipe")
    table.add_column("evidence", justify="right")
    table.add_column("runs", justify="right")
    table.add_column("signed")
    table.add_column("title")

    for c in cases:
        r = c.record
        n_evidence = len(r.evidence.questioned) + len(r.evidence.known)
        signed_marker = "[green]✓[/green]" if r.signed else ""
        mode_style = "[bold yellow]forensic[/bold yellow]" if r.mode == "forensic" else "research"
        table.add_row(
            _esc(r.id),
            mode_style,
            _esc(r.recipe),
            str(n_evidence),
            str(len(r.runs)),
            signed_marker,
            _esc(r.title),
        )
    console.print(table)


# ---------------------------------------------------------------------------
# open
# ---------------------------------------------------------------------------


@case_app.command("open")
def case_open(
    id: str = typer.Argument(..., help="Case id to open."),
    cases_dir: Path = typer.Option(  # noqa: B008
        DEFAULT_CASES_DIR, "--cases-dir"
    ),
) -> None:
    """Print the case path and a short summary (mode, recipe, examiner, signed, latest run)."""
    case = _resolve_case(cases_dir, id)
    r = case.record
    console.print(f"[bold]{_esc(r.id)}[/bold] — {_esc(r.title)}")
    console.print(f"  path:     {_esc(case.root)}")
    console.print(f"  mode:     {_esc(r.mode)}")
    console.print(f"  recipe:   {_esc(r.recipe)}")
    console.print(f"  examiner: {_esc(r.examiner)}")
    console.print(f"  signed:   {'yes' if r.signed else 'no'}")
    if r.latest_run:
        console.print(f"  latest run: {_esc(r.latest_run)}")


# ---------------------------------------------------------------------------
# status
# ---------------------------------------------------------------------------


@case_app.command("status")
def case_status(
    id: str = typer.Argument(..., help="Case id."),
    cases_dir: Path = typer.Option(  # noqa: B008
        DEFAULT_CASES_DIR, "--cases-dir"
    ),
    verify: bool = typer.Option(
        True,
        "--verify/--no-verify",
        help="Run a chain-of-custody check against the evidence files on disk.",
    ),
) -> None:
    """Full Case status: record fields, evidence inventory, custody check.

    Exits with code 2 if a custody mismatch is found (so CI / scripts can
    treat tampered cases as a hard failure).
    """
    case = _resolve_case(cases_dir, id)
    r = case.record

    console.print(f"[bold]{_esc(r.id)}[/bold] — {_esc(r.title)}")
    console.print(f"  created:   {_esc(r.created_at)}")
    console.print(f"  examiner:  {_esc(r.examiner)}")
    console.print(f"  mode:      [cyan]{_esc(r.mode)}[/cyan]")
    console.print(f"  recipe:    {_esc(r.recipe)}")
    console.print(f"  signed:    {'[green]yes[/green]' if r.signed else 'no'}")
    if r.signed:
        console.print(f"    signed_at: {_esc(r.signed_at)}")
        console.print(f"    signed_by: {_esc(r.signed_by)}")
    console.print(
        f"  hashes:    study={_esc(r.study_hash[:12])}…  corpus={_esc(r.corpus_hash[:12])}…"
    )
    console.print(
        f"  evidence:  questioned={len(r.evidence.questioned)}, "
        f"known={len(r.evidence.known)}, "
        f"control={'set' if r.evidence.control else 'none'}"
    )
    if r.evidence.control is not None:
        console.print(
            f"    control: id={_esc(r.evidence.control.corpus_id)}, n_docs={r.evidence.control.n_docs}"
        )
    console.print(
        f"  runs:      {len(r.runs)}" + (f" (latest={_esc(r.latest_run)})" if r.latest_run else "")
    )

    if r.signed:
        # Warn if the sealed state can no longer be reproduced (audit P1.1).
        seal = case.verify_seal()
        broken = [c for c in seal.checks if not c.ok and c.name != "signature"]
        if broken:
            console.print(
                "  [red]⚠ seal cannot be reproduced — run `bitig case verify` for detail:[/red]"
            )
            for c in broken:
                console.print(f"    [red]✗ {_esc(c.name)}: {_esc(c.detail)}[/red]")

    if verify:
        mismatches = case.verify_custody()
        if mismatches:
            console.print(
                "[red]custody mismatch — the following files no longer match their registered hash:[/red]"
            )
            for m in mismatches:
                console.print(f"  - {_esc(m.path)}  ([yellow]role={_esc(m.role)}[/yellow])")
            raise typer.Exit(code=2)
        console.print("  [green]custody: OK[/green]")
        stray = case.unregistered_evidence_files()
        if stray:
            console.print(
                "  [yellow]⚠ unregistered files under evidence/ (not analysed, not sealed; "
                "use `bitig case add-evidence`):[/yellow]"
            )
            for path in stray:
                console.print(f"    - {_esc(path)}")


# ---------------------------------------------------------------------------
# fork
# ---------------------------------------------------------------------------


@case_app.command("fork")
def case_fork(
    id: str = typer.Argument(..., help="Source case id."),
    new_id: str = typer.Argument(..., help="New case id (must not already exist)."),
    cases_dir: Path = typer.Option(  # noqa: B008
        DEFAULT_CASES_DIR, "--cases-dir"
    ),
    title: str | None = typer.Option(
        None,
        "--title",
        help="Title for the forked case (default: '<source title> (fork of <id>)').",
    ),
    examiner: str | None = typer.Option(
        None,
        "--examiner",
        help="Examiner for the forked case (default: copy from source).",
    ),
    acknowledge_mismatch: str | None = typer.Option(
        None,
        "--acknowledge-mismatch",
        help=(
            "Fork even though the source's evidence fails chain-of-custody; the value is "
            "the reason, recorded permanently in the fork."
        ),
    ),
) -> None:
    """Clone a Case into an unsigned descendant for further iteration."""
    try:
        _validate_case_id(id)  # the source id is a path component too (audit P1.3)
        forked = fork_case(
            cases_dir / id,
            new_id,
            cases_root=cases_dir,
            title=title,
            examiner=examiner,
            acknowledge_mismatch=acknowledge_mismatch,
        )
    except CaseError as exc:
        console.print(f"[red]error:[/red] {_esc(exc)}")
        raise typer.Exit(code=1) from exc
    except (KeyError, TypeError, ValueError, OSError) as exc:
        _exit_unreadable(id, exc)
    console.print(
        f"[green]forked[/green] {_esc(id)} → {_esc(forked.record.id)} at {_esc(forked.root)} (signed=no, runs=0)"
    )


# ---------------------------------------------------------------------------
# add-evidence / reacknowledge
# ---------------------------------------------------------------------------


@case_app.command("add-evidence")
def case_add_evidence(
    id: str = typer.Argument(..., help="Case id."),
    files: list[Path] = typer.Argument(  # noqa: B008
        ..., exists=True, dir_okay=False, help="Evidence file(s) to register."
    ),
    role: str = typer.Option(..., "--role", help="questioned | known"),
    author: str | None = typer.Option(
        None, "--author", help="Author label (required for known files)."
    ),
    cases_dir: Path = typer.Option(  # noqa: B008
        DEFAULT_CASES_DIR, "--cases-dir"
    ),
) -> None:
    """Copy file(s) into the case, hash them and register them as evidence.

    Only registered evidence is analysed and covered by the seal; files copied
    into evidence/ by hand are not.
    """
    if role not in {"questioned", "known"}:
        console.print("[red]error:[/red] --role must be 'questioned' or 'known'")
        raise typer.Exit(code=1)
    if role == "known" and not author:
        console.print("[red]error:[/red] known evidence needs --author")
        raise typer.Exit(code=1)
    case = _resolve_case(cases_dir, id)
    for f in files:
        try:
            entry = case.add_evidence(f, role=role, author=author)  # type: ignore[arg-type]
        except (CaseError, FileNotFoundError) as exc:
            console.print(f"[red]error:[/red] {_esc(exc)}")
            raise typer.Exit(code=1) from exc
        console.print(f"[green]registered[/green] {_esc(entry.path)}  sha256={entry.sha256[:12]}…")


@case_app.command("reacknowledge")
def case_reacknowledge(
    id: str = typer.Argument(..., help="Case id."),
    path: str = typer.Argument(..., help="Registered evidence path, e.g. evidence/known/a.txt."),
    reason: str = typer.Option(..., "--reason", help="Why the changed file is legitimate."),
    by: str | None = typer.Option(None, "--by", help="Who acknowledges (default: examiner)."),
    cases_dir: Path = typer.Option(  # noqa: B008
        DEFAULT_CASES_DIR, "--cases-dir"
    ),
) -> None:
    """Accept a changed evidence file's new hash, recorded in the sealed custody log.

    The case must be re-run afterwards before it can be signed.
    """
    case = _resolve_case(cases_dir, id)
    try:
        log = case.reacknowledge_evidence(path, reason=reason, by=by)
    except CaseError as exc:
        console.print(f"[red]error:[/red] {_esc(exc)}")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[yellow]re-acknowledged[/yellow] {_esc(log['path'])}: "
        f"{_esc(log['old_sha256'][:12])}… → {log['new_sha256'][:12]}… by {_esc(log['by'])}"
    )
    console.print(f"  Re-run the analysis before signing: bitig case run {_esc(case.record.id)}")


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


@case_app.command("run")
def case_run(
    id: str = typer.Argument(..., help="Case id to run."),
    cases_dir: Path = typer.Option(  # noqa: B008
        DEFAULT_CASES_DIR, "--cases-dir"
    ),
) -> None:
    """Run the Case's analysis on its registered evidence.

    Same guards as the GUI Run step: refuses a signed case, a custody mismatch,
    an edited study.yaml or incomplete verification inputs. Exit codes:
    0 = every method succeeded, 1 = some or all methods failed,
    2 = run blocked (nothing was run).
    """
    from bitig.case_run import perform_run

    case = _resolve_case(cases_dir, id)
    outcome = perform_run(case)
    for m in outcome.methods:
        if m.ok:
            console.print(f"  [green]✓[/green] {_esc(m.method_id)}")
        else:
            console.print(f"  [red]✗[/red] {_esc(m.method_id)} — {_esc(m.error)}")
    if outcome.run_id and outcome.status != "blocked":
        console.print(f"  run: {_esc(case.runs_dir / outcome.run_id)}")
    if outcome.status == "succeeded":
        console.print(f"[green]succeeded[/green] — {_esc(outcome.message)}")
        return
    if outcome.status == "blocked":
        console.print(f"[red]blocked[/red] — {_esc(outcome.message)}")
        raise typer.Exit(code=2)
    color = "yellow" if outcome.status == "partial" else "red"
    console.print(f"[{color}]{outcome.status}[/{color}] — {_esc(outcome.message)}")
    raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# sign
# ---------------------------------------------------------------------------


@case_app.command("sign")
def case_sign(
    id: str = typer.Argument(..., help="Case id to sign."),
    signed_by: str | None = typer.Option(
        None, "--signed-by", help="Override signer name (default: case examiner)."
    ),
    signature_plugin: str | None = typer.Option(
        None,
        "--signature-plugin",
        help=(
            "Optional cryptographic signature plugin to wrap signed.json. "
            f"Available: {', '.join(sorted(SIGNATURE_PLUGINS))}. "
            "Default is chain-of-custody only (no cryptographic signature)."
        ),
    ),
    cases_dir: Path = typer.Option(  # noqa: B008
        DEFAULT_CASES_DIR, "--cases-dir"
    ),
) -> None:
    """Sign & lock a Case. The Case becomes read-only after this."""
    case = _resolve_case(cases_dir, id)
    try:
        plugin = get_signature_plugin(signature_plugin)
    except (KeyError, ValueError) as exc:
        console.print(f"[red]error:[/red] {_esc(exc)}")
        raise typer.Exit(code=1) from exc

    try:
        payload = case.mark_signed(signed_by=signed_by, signature_plugin=plugin)
    except CaseError as exc:
        console.print(f"[red]error:[/red] {_esc(exc)}")
        raise typer.Exit(code=1) from exc
    console.print(
        f"[green]signed[/green] {_esc(case.record.id)} "
        f"at {_esc(payload['signed_at'])} by {_esc(payload['signed_by'])}"
    )
    console.print(f"  signature plugin: {payload.get('signature_plugin_id', 'null')}")
    console.print(f"  case_state_hash:  {payload['case_state_hash']}")
    if "signature" in payload:
        sig = payload["signature"]
        console.print(
            f"  signature:        {sig['algorithm']} key_fp={sig.get('key_fingerprint', '?')}"
        )
    console.print(f"  bitig_version:    {payload['bitig_version']}")
    console.print(f"  signed.json:      {_esc(case.report_dir / 'signed.json')}")


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


@case_app.command("verify")
def case_verify(
    id: str = typer.Argument(..., help="Case id to verify."),
    key: str | None = typer.Option(
        None,
        "--key",
        help="Signature key for cryptographic plugins (HMAC). Falls back to $BITIG_SIGNATURE_KEY.",
    ),
    cases_dir: Path = typer.Option(  # noqa: B008
        DEFAULT_CASES_DIR, "--cases-dir"
    ),
) -> None:
    """Verify a signed Case's chain-of-custody seal.

    Recomputes every sealed quantity from disk and compares it to signed.json.
    Exit codes: 0 = seal verified (valid HMAC signature), 1 = case is not
    signed, 2 = seal broken (tamper / mismatch), 3 = hashes intact but the seal
    is a Null seal (not tamper-evident), 4 = hashes intact but the HMAC
    signature cannot be checked (no key). Scriptable in CI.

    An explicit --key always requires a valid HMAC signature. A key found only
    in $BITIG_SIGNATURE_KEY checks HMAC seals but leaves a Null seal at exit 3.
    """
    case = _resolve_case(cases_dir, id)
    result = case.verify_seal(signature_key=key)
    status = result.status

    if status == "not_signed":
        console.print(f"[yellow]{_esc(id)} is not signed — nothing to verify.[/yellow]")
        raise typer.Exit(code=1)

    for c in result.checks:
        if c.ok:
            mark = "[green]✓[/green]"
        elif c.unverifiable:
            mark = "[yellow]?[/yellow]"
        else:
            mark = "[red]✗[/red]"
        console.print(f"  {mark} {_esc(c.name)}: {_esc(c.detail)}")

    if status == "verified":
        console.print(f"[green]seal verified[/green] — {_esc(case.record.id)} is intact")
    elif status == "unsigned":
        console.print(
            f"[yellow]UNSIGNED[/yellow] — hashes consistent, but {_esc(case.record.id)} has a Null "
            "seal: this is not evidence against tampering by anyone with write access. "
            "Sign with --signature-plugin hmac for a tamper-evident seal."
        )
        raise typer.Exit(code=3)
    elif status == "unverifiable":
        console.print(
            f"[yellow]CANNOT VERIFY[/yellow] — hashes consistent, but {_esc(case.record.id)} carries "
            "an HMAC signature and no key was given (--key or $BITIG_SIGNATURE_KEY)."
        )
        raise typer.Exit(code=4)
    else:
        console.print(f"[red]SEAL BROKEN[/red] — {_esc(case.record.id)} failed verification")
        raise typer.Exit(code=2)
