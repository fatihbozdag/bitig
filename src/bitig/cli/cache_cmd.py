"""`bitig cache [size|list|clear]` — inspect and manage the DocBin cache."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape

from bitig.preprocess.cache import DocBinCache

console = Console()

cache_app = typer.Typer(
    name="cache",
    help="Inspect and manage the DocBin cache.",
    no_args_is_help=True,
)


def _open_cache(cache_dir: Path) -> DocBinCache | None:
    """Return the DocBin cache, or None if there is none (opening it would create it)."""
    docbin_dir = cache_dir / "docbin"
    if not docbin_dir.is_dir():
        console.print(f"no cache at {escape(str(docbin_dir))}")
        return None
    return DocBinCache(docbin_dir)


@cache_app.command("size")
def cache_size(
    cache_dir: Path = typer.Option(Path(".bitig/cache"), "--cache-dir"),  # noqa: B008
) -> None:
    """Show total bytes stored in the DocBin cache."""
    cache = _open_cache(cache_dir)
    if cache is None:
        return
    console.print(f"{cache.size_bytes()} bytes across {len(cache.keys())} entries")


@cache_app.command("list")
def cache_list(
    cache_dir: Path = typer.Option(Path(".bitig/cache"), "--cache-dir"),  # noqa: B008
) -> None:
    """List cache keys."""
    cache = _open_cache(cache_dir)
    if cache is None:
        return
    for key in cache.keys():  # noqa: SIM118  # DocBinCache.keys() is a method returning list[str]
        console.print(key)


@cache_app.command("clear")
def cache_clear(
    cache_dir: Path = typer.Option(Path(".bitig/cache"), "--cache-dir"),  # noqa: B008
) -> None:
    """Delete every entry from the DocBin cache."""
    cache = _open_cache(cache_dir)
    if cache is None:
        return
    n = len(cache.keys())
    cache.clear()
    console.print(f"cleared {n} entries from {escape(str(cache_dir / 'docbin'))}")
