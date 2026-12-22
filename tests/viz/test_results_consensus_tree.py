"""The consensus figure shows the tree of the result, each clade with its own support."""

from __future__ import annotations

import itertools
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure

matplotlib.use("Agg")

from bitig.config.schema import MethodConfig
from bitig.corpus import Corpus, Document
from bitig.methods.consensus import BootstrapConsensus
from bitig.runner import _emit_default_plot
from bitig.viz import plot_bootstrap_consensus_tree

_FED = Path(__file__).parent.parent / "fixtures" / "federalist"


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def fitted():
    docs = [
        Document(id=p.stem, text=p.read_text(encoding="utf-8")) for p in sorted(_FED.glob("*.txt"))
    ]
    corpus = Corpus(documents=docs)
    return corpus, BootstrapConsensus(mfw_bands=[100, 200], replicates=25).fit_transform(corpus)


def _drawn_clades(fig: Figure) -> dict[frozenset[str], str]:
    """Read clades and labels back from the lines: a node's leaves are those its line reaches."""
    ax = fig.axes[0]
    names = [t.get_text() for t in ax.get_yticklabels()]
    lines = [tuple(zip(*ln.get_data(), strict=True)) for ln in ax.lines]
    vertical = {ln[0][0]: [] for ln in lines if ln[0][0] == ln[1][0]}
    for (x0, y0), (x1, y1) in lines:
        if x0 == x1:
            vertical[x0].append((y0, y1))

    def reach(x: float, y: float) -> set[str]:
        low, high = next(v for v in vertical[x] if v[0] <= y <= v[1])
        found: set[str] = set()
        for (x0, y0), (x1, _) in lines:
            if x0 == x < x1 and low <= y0 <= high:
                found |= {names[round(y0)]} if x1 == 0 else reach(x1, y0)
        return found

    return {frozenset(reach(*t.xy)): t.get_text() for t in ax.texts}


def test_figure_draws_the_accepted_clades_with_their_own_support(fitted) -> None:
    v = fitted[1].values
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = plot_bootstrap_consensus_tree(
            v["support"], v["document_ids"], clades=v["consensus_clades"]
        )
    expected = {
        frozenset(c["members"]): f"{round(c['support'] * 100)}%" for c in v["consensus_clades"]
    }
    assert expected and _drawn_clades(fig) == expected
    shown = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert sorted(shown) == sorted(v["document_ids"])


def test_support_is_not_an_average_of_neighbouring_clades() -> None:
    """Nested clades keep their numbers although the inner one has less support."""
    clades = [
        {"members": ["a", "b", "c"], "support": 0.95, "eligible_trees": 40},
        {"members": ["a", "b"], "support": 0.55, "eligible_trees": 60},
    ]
    fig = plot_bootstrap_consensus_tree({"d,e": 1.0}, list("edcba"), clades=clades)
    assert _drawn_clades(fig) == {frozenset("abc"): "95%", frozenset("ab"): "55%"}


def test_unresolved_documents_form_a_polytomy() -> None:
    fig = plot_bootstrap_consensus_tree({"a,b": 0.2}, list("abcd"), clades=[])
    ax = fig.axes[0]
    assert not ax.texts
    assert len({ln.get_xdata()[0] for ln in ax.lines}) == 1
    assert len(ax.lines) == 5  # one shared vertical line and one branch per document


def test_old_results_without_the_clade_list_still_plot(fitted) -> None:
    v = fitted[1].values
    with pytest.warns(UserWarning, match="re-run older results"):
        fig = plot_bootstrap_consensus_tree(v["support"], v["document_ids"])
    assert "may rest on one tree" in fig.axes[0].get_xlabel()
    drawn = _drawn_clades(fig)
    assert drawn
    for members, label in drawn.items():
        assert label == f"{round(v['support'][','.join(sorted(members))] * 100)}%"


def test_contradicting_or_unknown_clades_are_refused() -> None:
    def clade(members: str) -> dict:
        return {"members": list(members), "support": 0.9}

    with pytest.raises(ValueError, match="contradict"):
        plot_bootstrap_consensus_tree({}, list("abc"), clades=[clade("ab"), clade("bc")])
    with pytest.raises(ValueError, match="not among the leaves"):
        plot_bootstrap_consensus_tree({}, list("abc"), clades=[clade("ax")])


def test_names_do_not_overlap_in_a_large_or_long_named_corpus() -> None:
    leaves = [f"a rather long document name, volume {i:02d}" for i in range(80)]
    clades = [{"members": leaves[:k], "support": 0.9} for k in range(2, 14)]
    fig = plot_bootstrap_consensus_tree({}, leaves, clades=clades)
    fig.canvas.draw()
    ax = fig.axes[0]
    boxes = [t.get_window_extent() for t in ax.get_yticklabels()]
    assert not any(a.overlaps(b) for a, b in itertools.pairwise(boxes))
    percents = [t.get_window_extent() for t in ax.texts]
    assert not any(a.overlaps(b) for a, b in itertools.combinations(percents, 2))


def test_run_draws_the_clades_of_the_result(fitted, tmp_path: Path, monkeypatch) -> None:
    corpus, result = fitted
    figures: list[Figure] = []
    monkeypatch.setattr(Figure, "savefig", lambda self, *a, **k: figures.append(self))
    cfg = MethodConfig(id="c", kind="consensus")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _emit_default_plot(method_cfg=cfg, method_dir=tmp_path, result=result, corpus=corpus)
    expected = {frozenset(c["members"]) for c in result.values["consensus_clades"]}
    assert set(_drawn_clades(figures[0])) == expected
