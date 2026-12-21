"""`bitig report <result-dir>` — generate an HTML/MD report from a run directory."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape

from bitig.report import build_report
from bitig.report.render import result_dirs

console = Console()


def report_command(
    result_dir: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True),  # noqa: B008
    output: Path = typer.Option(Path("report.html"), "--output", "-o"),  # noqa: B008
    format: str = typer.Option("html", "--format", help="html | md"),
    title: str = typer.Option("bitig study", "--title"),
) -> None:
    """Generate an HTML or Markdown report from a bitig run directory."""
    if format not in ("html", "md"):
        console.print(f"[red]error:[/red] format must be 'html' or 'md', got {format!r}")
        raise typer.Exit(code=1)
    if not result_dirs(result_dir):
        console.print(
            f"[red]error:[/red] no result.json in {escape(str(result_dir))} or its "
            "subdirectories; no report written"
        )
        raise typer.Exit(code=1)
    out = build_report(result_dir, output=output, format=format, title=title)  # type: ignore[arg-type]
    console.print(f"[green]wrote[/green] {escape(str(out))}")
