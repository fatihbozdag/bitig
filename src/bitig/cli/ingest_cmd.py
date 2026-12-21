"""`bitig ingest <path>` — parse a corpus and populate the DocBin cache."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape

from bitig.cli._common import fail
from bitig.io import load_corpus
from bitig.preprocess.pipeline import SpacyPipeline

console = Console()


def ingest_command(
    path: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True),  # noqa: B008
    metadata: Path | None = typer.Option(  # noqa: B008
        None,
        "--metadata",
        "-m",
        exists=True,
        dir_okay=False,
        help="TSV file mapping filename to metadata fields.",
    ),
    strict: bool = typer.Option(
        True, "--strict/--no-strict", help="Every file must have metadata."
    ),
    cache_dir: Path = typer.Option(  # noqa: B008
        Path(".bitig/cache"), "--cache-dir", help="Directory for the DocBin cache."
    ),
    spacy_model: str | None = typer.Option(
        None,
        "--spacy-model",
        help="spaCy model name. Default: resolved from --language.",
    ),
    exclude: list[str] | None = typer.Option(  # noqa: B008
        None, "--exclude", help="spaCy pipeline components to skip."
    ),
    language: str = typer.Option(
        "en",
        "--language",
        "-l",
        help="Corpus language code (en, tr, de, es, fr). Default: en.",
    ),
) -> None:
    """Parse a corpus directory and cache spaCy parses."""
    corpus = load_corpus(path, metadata=metadata, strict=strict, language=language)
    console.print(
        f"[green]loaded[/green] {len(corpus)} documents from {escape(str(path))} "
        f"(language={escape(language)})"
    )

    pipe = SpacyPipeline(
        language=language,
        model=spacy_model,
        # An explicit --spacy-model is loaded by spaCy even where the language defaults to Stanza.
        backend="spacy" if spacy_model is not None else None,
        cache_dir=cache_dir / "docbin",
        exclude=exclude or [],
    )

    docbin_before = set(pipe.cache.keys())
    try:
        pipe.parse(corpus)
    except RuntimeError as exc:
        # The Stanza model for the language is not downloaded; the message says how to get it.
        fail(exc)
    docbin_after = set(pipe.cache.keys())
    newly_parsed = len(docbin_after - docbin_before)
    cached_hits = len(corpus) - newly_parsed

    console.print(
        f"[green]parsed[/green] {len(corpus)} documents"
        f" ({cached_hits} cached, {newly_parsed} newly parsed)"
    )
    console.print(f"  cache: {escape(str(cache_dir / 'docbin'))} ({pipe.cache.size_bytes()} bytes)")
