"""Figures on inputs that used to crash, warn or come out unreadable."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")

import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.cluster.hierarchy import linkage

from bitig.viz import (
    plot_bootstrap_consensus_tree,
    plot_confusion_matrix,
    plot_dendrogram,
    plot_distance_heatmap,
    plot_rolling_delta,
    plot_zeta,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _rolling_table(n_docs: int, n_windows: int, step: int = 500) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "doc_id": f"d{d}",
                "window_start_token": w * step,
                "window_end_token": w * step + 2000,
                "nearest_author": "AB"[w % 2],
                "distance_A": 1.0 + 0.01 * w,
                "distance_B": 1.1,
            }
            for d in range(n_docs)
            for w in range(n_windows)
        ]
    )


def test_distance_heatmap_without_labels() -> None:
    assert plot_distance_heatmap(np.ones((3, 3))).axes


def test_normalised_confusion_matrix_has_no_blank_row() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fig = plot_confusion_matrix(np.array(["A", "B"]), np.array(["A", "C"]), normalize=True)
    values = np.ma.filled(fig.axes[0].collections[0].get_array().astype(float), np.nan)
    assert values.ravel().tolist() == [1, 0, 0, 0, 0, 1, 0, 0, 0]


@pytest.mark.parametrize(("n_windows", "width"), [(30, 500), (1, 2000)])
def test_rolling_delta_strip_covers_each_window(n_windows: int, width: int) -> None:
    fig = plot_rolling_delta(_rolling_table(1, n_windows))
    strips = fig.axes[0].patches
    assert len(strips) == n_windows
    # axvspan gives a Polygon before matplotlib 3.9 and a Rectangle since.
    extents = [p.get_path().get_extents(p.get_patch_transform()) for p in strips]
    assert {round(e.width) for e in extents} == {width}


def test_zeta_words_at_one_point_share_a_label() -> None:
    words = [f"w{i}" for i in range(60)]
    df_a = pd.DataFrame({"word": words, "zeta": 0.75, "prop_a": 0.75, "prop_b": 0.0})
    df_b = pd.DataFrame({"word": ["x", "y"], "zeta": -1.0, "prop_a": 0.0, "prop_b": [1.0, 0.75]})
    texts = [t.get_text() for t in plot_zeta(df_a, df_b).axes[0].texts]
    assert len(texts) == 3
    assert texts[0].startswith("w0, w1,")
    assert texts[0].replace("\n", " ").endswith("w44, +15 more")
    assert texts[1:] == ["x", "y"]


def test_dendrogram_labels_do_not_overlap() -> None:
    ids = [f"fed_{i:02d}" for i in range(9)]
    Z = linkage(np.random.default_rng(0).normal(size=(9, 4)), "ward")
    ax = plot_dendrogram(Z, labels=ids).axes[0]
    boxes = [t.get_window_extent() for t in ax.get_xticklabels()]
    assert not any(a.overlaps(b) for a, b in itertools.pairwise(boxes))
    assert ax.get_ylabel() == "distance"

    ax = plot_dendrogram(Z, labels=ids, orientation="right").axes[0]
    assert ax.get_xlabel() == "distance"
    assert {t.get_rotation() for t in ax.get_yticklabels()} == {0}


def test_consensus_tree_reads_support_for_ids_with_commas() -> None:
    leaves = ["H, 01", "H, 02", "M, 01", "M, 02"]
    fig = plot_bootstrap_consensus_tree({"H, 01,H, 02": 0.9, "M, 01,M, 02": 0.8}, leaves)
    assert sorted(t.get_text() for t in fig.axes[0].texts) == ["80%", "90%"]


def test_consensus_tree_warns_about_ambiguous_support_keys() -> None:
    # "a,b,c" is {a, "b,c"} or {"a,b", c}: drawing either would be a guess.
    with pytest.warns(UserWarning, match="1 of 1 clades are missing"):
        fig = plot_bootstrap_consensus_tree({"a,b,c": 0.9}, ["a", "b,c", "a,b", "c"])
    assert not fig.axes[0].texts


class TestPlotly:
    @pytest.fixture(autouse=True)
    def _plotly(self) -> None:
        pytest.importorskip("plotly")

    def test_rolling_delta_with_many_documents(self) -> None:
        from bitig.viz.plotly import plot_rolling_delta as interactive

        assert len(interactive(_rolling_table(15, 3)).data) == 15 * 3

    def test_date_like_ids_are_categories(self) -> None:
        from bitig.viz import plotly as interactive

        ids = ["1787-11-27", "1787-12-01"]
        bars = interactive.plot_imposters_scores(
            pd.DataFrame({"target_id": ids, "score": [0.2, 0.9]})
        )
        assert bars.layout.xaxis.type == "category"

        square = np.eye(2)
        for fig in (
            interactive.plot_distance_heatmap(square, labels=ids),
            interactive.plot_posterior_heatmap(square, ids, ids),
            interactive.plot_confusion_matrix(np.array(ids), np.array(ids)),
        ):
            assert fig.layout.xaxis.type == "category"
            assert fig.layout.yaxis.type == "category"
            assert fig.layout.yaxis.autorange == "reversed"
        assert interactive.plot_distance_heatmap(square).layout.xaxis.type is None
