"""`bitig bayesian <corpus>` — Bayesian authorship attribution."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from bitig.cli._common import IN_SAMPLE_NOTE, label_column, require_features, split_train_test
from bitig.features import MFWExtractor
from bitig.io import load_corpus
from bitig.methods.bayesian import BayesianAuthorshipAttributor

console = Console()


def bayesian_command(
    path: Path = typer.Argument(..., exists=True, file_okay=False, dir_okay=True),  # noqa: B008
    metadata: Path = typer.Option(  # noqa: B008
        ..., "--metadata", "-m", exists=True, dir_okay=False
    ),
    group_by: str = typer.Option("author", "--group-by"),
    test_filter: str | None = typer.Option(
        None,
        "--test-filter",
        help="Key=value (e.g. 'role=test') selecting held-out documents; "
        "if not provided, fit+predict on the entire corpus (in-sample).",
    ),
    mfw: int = typer.Option(500, "--mfw", min=1),
    prior_alpha: float = typer.Option(1.0, "--prior-alpha"),
) -> None:
    """Wallace-Mosteller Bayesian authorship attribution."""
    corpus = load_corpus(path, metadata=metadata)
    train, test = split_train_test(corpus, test_filter)
    labels = np.array(label_column(train, group_by))

    ex = MFWExtractor(n=mfw, min_df=2, scale="none", lowercase=True)
    train_fm = ex.fit_transform(train)
    require_features(train_fm, min_df=2)
    test_fm = ex.transform(test)

    clf = BayesianAuthorshipAttributor(prior_alpha=prior_alpha).fit(train_fm, labels)
    preds = clf.predict(test_fm)
    probs = clf.predict_proba(test_fm)

    table = Table(title=f"Bayesian attribution — prior_alpha={prior_alpha}, mfw={mfw}")
    table.add_column("doc_id", style="cyan")
    table.add_column(f"{escape(group_by)} (observed)")
    table.add_column("predicted")
    table.add_column("max p(author)")
    for doc, pred, prob in zip(test.documents, preds, probs, strict=True):
        observed = doc.metadata.get(group_by, "<unknown>")
        table.add_row(escape(doc.id), escape(str(observed)), escape(str(pred)), f"{prob.max():.3f}")
    console.print(table)
    if test_filter is None:
        console.print(IN_SAMPLE_NOTE)
