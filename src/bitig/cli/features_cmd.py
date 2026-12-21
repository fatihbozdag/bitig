"""`bitig features <corpus>` — build a feature matrix and persist to parquet."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape

from bitig.cli._common import fail, require_features
from bitig.features import (
    CharNgramExtractor,
    FunctionWordExtractor,
    MFWExtractor,
    PunctuationExtractor,
    WordNgramExtractor,
)
from bitig.io import load_corpus

console = Console()

_EXTRACTORS = {
    "mfw": MFWExtractor,
    "char_ngram": CharNgramExtractor,
    "word_ngram": WordNgramExtractor,
    "function_word": FunctionWordExtractor,
    "punctuation": PunctuationExtractor,
}
_SCALES = ("none", "zscore", "l1", "l2")


def features_command(
    path: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True),  # noqa: B008
    type: str = typer.Option("mfw", "--type", help=f"Feature type: one of {sorted(_EXTRACTORS)}"),
    n: int | None = typer.Option(
        None,
        "--n",
        min=1,
        help="Top-N for mfw (default 1000), or the n-gram order "
        "(default 3 for char_ngram, 1 for word_ngram)",
    ),
    min_df: int = typer.Option(1, "--min-df", min=1, help="Minimum document frequency (mfw only)"),
    scale: str | None = typer.Option(
        None,
        "--scale",
        help="none | zscore | l1 | l2 (default zscore for mfw and the n-gram types, none for "
        "function_word; not available for punctuation)",
    ),
    lowercase: bool = typer.Option(False, "--lowercase", help="Lowercase first (mfw only)"),
    metadata: Path | None = typer.Option(None, "--metadata", "-m", exists=True, dir_okay=False),  # noqa: B008
    output: Path = typer.Option(Path("features.parquet"), "--output", "-o"),  # noqa: B008
) -> None:
    """Build a feature matrix from a corpus and save to parquet."""
    if type not in _EXTRACTORS:
        fail(f"unknown feature type {type!r}. Known: {sorted(_EXTRACTORS)}")
    if scale is not None and scale not in _SCALES:
        fail(f"unknown scale {scale!r}. Known: {', '.join(_SCALES)}")
    if type == "punctuation" and scale is not None:
        fail("--scale is not available for --type punctuation, which writes raw counts")

    corpus = load_corpus(path, metadata=metadata)
    console.print(f"[green]loaded[/green] {len(corpus)} documents")

    extractor_cls = _EXTRACTORS[type]
    if type == "mfw":
        extractor = extractor_cls(
            n=1000 if n is None else n,
            min_df=min_df,
            scale=scale or "zscore",
            lowercase=lowercase,
        )
    elif type in ("char_ngram", "word_ngram"):
        # Without --n, the extractor's own default order applies.
        order = {} if n is None else {"n": n}
        extractor = extractor_cls(**order, scale=scale or "zscore")
    elif type == "function_word":
        extractor = extractor_cls(scale=scale or "none")
    else:
        extractor = extractor_cls()

    fm = extractor.fit_transform(corpus)
    require_features(fm, min_df=min_df)
    df = fm.as_dataframe()
    df.to_parquet(output)
    console.print(
        f"[green]wrote[/green] {escape(str(output))} "
        f"({fm.X.shape[0]} docs x {fm.n_features} features)"
    )
