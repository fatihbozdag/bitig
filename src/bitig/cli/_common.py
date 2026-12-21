"""Helpers shared by the CLI commands: error reporting, train/test splits, label columns."""

from __future__ import annotations

import os
from typing import Any, NoReturn

import typer
import yaml
from rich.console import Console
from rich.markup import escape
from typer.core import TyperGroup

from bitig.corpus import Corpus
from bitig.features import FeatureMatrix
from bitig.plumbing.logging import get_logger

console = Console()
_log = get_logger(__name__)

IN_SAMPLE_NOTE = (
    "[yellow]note:[/yellow] every document was also used for training; these matches are "
    "in-sample, not an accuracy estimate (use --test-filter or `bitig classify`)"
)


def fail(message: object) -> NoReturn:
    """Print `message` as an error line and exit with code 1."""
    console.print(f"[red]error:[/red] {escape(str(message))}")
    raise typer.Exit(code=1)


def _describe(exc: Exception) -> str:
    """One readable line for an exception that reached the top of the CLI."""
    text = str(exc)
    if isinstance(exc, KeyError) and exc.args:
        # str(KeyError) is the repr of its argument; a bare key needs a word of context.
        key = exc.args[0]
        return key if isinstance(key, str) and " " in key else f"unknown key {key!r}"
    if not text:
        return type(exc).__name__
    if isinstance(exc, FileNotFoundError | NotADirectoryError) and exc.errno is None:
        # Raised with only a path as the message.
        return f"{type(exc).__name__}: {text}"
    return text


class BitigGroup(TyperGroup):
    """Root command group that turns user mistakes into one error line.

    A bad path, malformed metadata or an invalid parameter value surfaces as one of the
    exceptions below. Set BITIG_DEBUG=1 to get the full traceback instead.
    """

    def invoke(self, ctx: Any) -> Any:
        try:
            return super().invoke(ctx)
        except BrokenPipeError:
            raise  # `bitig ... | head`: handled by click itself
        except (ValueError, OSError, KeyError, ImportError, yaml.YAMLError) as exc:
            if os.environ.get("BITIG_DEBUG"):
                raise
            _log.debug("command failed", exc_info=True)
            fail(_describe(exc))


def split_train_test(corpus: Corpus, test_filter: str | None) -> tuple[Corpus, Corpus]:
    """Return (train, test) for a `--test-filter key=value`; without one, both are `corpus`."""
    if test_filter is None:
        return corpus, corpus
    key, sep, value = test_filter.partition("=")
    if not sep or not key:
        fail(f"--test-filter must be 'key=value'; got {test_filter!r}")
    test = corpus.filter(**{key: value})
    if not test.documents:
        fail(f"--test-filter {test_filter!r} matched no documents")
    held_out = {id(d) for d in test.documents}
    train = Corpus(
        documents=[d for d in corpus.documents if id(d) not in held_out],
        language=corpus.language,
    )
    if not train.documents:
        fail(f"--test-filter {test_filter!r} matches every document; nothing left to train on")
    return train, test


def label_column(corpus: Corpus, name: str, *, allow_blank: bool = False) -> list[Any]:
    """Return the metadata column `name`, refusing one that is missing or has no label.

    A partly blank column is refused too, unless `allow_blank` is set.
    """
    values = corpus.metadata_column(name)
    unlabelled = [d.id for d, v in zip(corpus.documents, values, strict=True) if v is None]
    if len(unlabelled) == len(values):
        available = sorted({k for d in corpus.documents for k in d.metadata if k})
        if name in available:
            fail(f"metadata column {name!r} is blank for all {len(values)} document(s)")
        fail(f"no metadata column {name!r}; available: {', '.join(available) or 'none'}")
    if unlabelled and not allow_blank:
        fail(
            f"metadata column {name!r} is blank for {len(unlabelled)} document(s): "
            f"{', '.join(unlabelled)}"
        )
    return values


def require_features(fm: FeatureMatrix, *, min_df: int) -> None:
    """Refuse a matrix with no columns; every method would return a meaningless answer."""
    if fm.X.shape[1] == 0:
        fail(
            "no features left: every candidate word was removed "
            f"({fm.X.shape[0]} document(s) to build them from, "
            f"minimum document frequency {min_df})"
        )
