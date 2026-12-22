"""Matplotlib renderers for every major bitig plot type."""

from __future__ import annotations

import textwrap
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from scipy.cluster.hierarchy import dendrogram as scipy_dendrogram
from sklearn.metrics import confusion_matrix

from bitig.methods.consensus import nest_clades, select_compatible_clades
from bitig.viz.style import figure_size


def plot_dendrogram(
    linkage_matrix: np.ndarray,
    *,
    labels: list[str] | None = None,
    title: str = "Dendrogram",
    orientation: str = "top",
) -> Figure:
    fig, ax = plt.subplots(figsize=figure_size("one_and_half"))
    leaves_on_x = orientation in ("top", "bottom")
    scipy_dendrogram(
        linkage_matrix,
        labels=labels,
        orientation=orientation,
        leaf_rotation=90 if leaves_on_x else 0,
        ax=ax,
    )
    if leaves_on_x:
        ax.set_ylabel("distance")
    else:
        ax.set_xlabel("distance")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_scatter_2d(
    coordinates: np.ndarray,
    *,
    labels: list[str] | None = None,
    groups: list[str] | None = None,
    title: str = "2D projection",
) -> Figure:
    fig, ax = plt.subplots(figsize=figure_size("single"))
    if groups is not None:
        unique = sorted(set(groups))
        palette = sns.color_palette(n_colors=len(unique))
        for i, g in enumerate(unique):
            mask = np.array([gg == g for gg in groups])
            ax.scatter(coordinates[mask, 0], coordinates[mask, 1], label=g, color=palette[i], s=40)
        ax.legend(fontsize=7)
    else:
        ax.scatter(coordinates[:, 0], coordinates[:, 1], s=40)
    if labels is not None:
        for i, label in enumerate(labels):
            ax.annotate(label, (coordinates[i, 0], coordinates[i, 1]), fontsize=6, alpha=0.7)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_distance_heatmap(
    distances: np.ndarray,
    *,
    labels: list[str] | None = None,
    title: str = "Distance heatmap",
    cmap: str = "viridis",
) -> Figure:
    fig, ax = plt.subplots(figsize=figure_size("one_and_half"))
    ticks = labels if labels is not None else "auto"
    sns.heatmap(
        distances,
        xticklabels=ticks,
        yticklabels=ticks,
        cmap=cmap,
        square=True,
        ax=ax,
        cbar_kws={"label": "distance"},
    )
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    normalize: bool = False,
    title: str = "Confusion matrix",
) -> Figure:
    # sklearn's own normalisation gives 0, not NaN, for a class that never occurs in y_true.
    cm = confusion_matrix(y_true, y_pred, normalize="true" if normalize else None)
    labels = sorted(set(np.concatenate([y_true, y_pred])))
    fig, ax = plt.subplots(figsize=figure_size("single"))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f" if normalize else "d",
        xticklabels=labels,
        yticklabels=labels,
        cmap="Blues",
        ax=ax,
    )
    ax.set_xlabel("predicted")
    ax.set_ylabel("observed")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_feature_importance(
    names: list[str],
    importance: np.ndarray,
    *,
    top_n: int = 20,
    title: str = "Feature importance",
) -> Figure:
    order = np.argsort(importance)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=figure_size("single"))
    ax.barh([names[i] for i in order][::-1], importance[order][::-1])
    ax.set_xlabel("importance")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def _clade_members(clade: str, leaves: set[str]) -> list[str] | None:
    """Split a comma-joined support key into leaf ids that may themselves contain commas.

    Returns None when the key cannot be read, or can be read in more than one way.
    """
    parts = clade.split(",")
    # readings[i]: the ways to read parts[i:] as leaf ids; two are enough to see ambiguity.
    readings: list[list[list[str]]] = [[] for _ in parts] + [[[]]]
    for i in reversed(range(len(parts))):
        for j in range(i + 1, len(parts) + 1):
            leaf = ",".join(parts[i:j])
            if leaf in leaves:
                readings[i] += [[leaf, *rest] for rest in readings[j]]
        readings[i] = readings[i][:2]
    return readings[0][0] if len(readings[0]) == 1 else None


def _clades_from_support(
    support: dict[str, float], leaves: list[str]
) -> dict[frozenset[str], float]:
    """Read a support map whose keys are comma-joined leaf ids; unknown ids are ignored."""
    known = set(leaves)
    commas_in_ids = any("," in leaf for leaf in leaves)
    clades: dict[frozenset[str], float] = {}
    unreadable = 0
    for clade_str, freq in support.items():
        if commas_in_ids:
            parsed = _clade_members(clade_str, known)
            if parsed is None:
                unreadable += 1
                continue
            members = frozenset(parsed)
        else:
            members = frozenset(m.strip() for m in clade_str.split(",")) & known
        if len(members) >= 2:
            clades[members] = float(freq)

    if unreadable:
        warnings.warn(
            f"{unreadable} of {len(support)} clades are missing from the consensus plot: "
            "document ids contain commas, so their support keys cannot be split reliably",
            UserWarning,
            stacklevel=3,
        )
    return clades


def plot_bootstrap_consensus_tree(
    support: dict[str, float],
    leaves: list[str],
    *,
    clades: Sequence[Mapping[str, Any]] | None = None,
    title: str = "Bootstrap consensus tree",
    min_support_annotate: float = 0.0,
) -> Figure:
    """Draw a bootstrap consensus tree, each clade labelled with its own support.

    Pass the `consensus_clades` value of a BootstrapConsensus result as `clades`: the figure then
    shows the same tree as the result's Newick string. Each entry needs `members` (leaf ids) and
    `support` (a fraction in [0, 1]); clades that contradict each other raise ValueError.

    Results written before `consensus_clades` existed only have `support`, which maps
    comma-joined leaf ids to support. Without `clades`, the tree is built from the entries above
    0.5, taken in descending support while they fit together. How many trees stand behind an
    entry is not known then, so a clade seen in a single tree can be drawn with 100%; a
    UserWarning and the figure say so.

    Groups that no clade resolves share one vertical line (a polytomy). The tree has no
    distance scale: horizontal positions show nesting only. Labels below `min_support_annotate`
    are left out.
    """
    if len(leaves) < 2:
        raise ValueError("plot_bootstrap_consensus_tree needs at least 2 leaves")

    note = "% = clade support; branch lengths have no meaning"
    if clades is None:
        readable = _clades_from_support(support, leaves)
        tree = select_compatible_clades({c: s for c, s in readable.items() if s > 0.5})
        if tree:
            # The figure outlives the warning, so it carries the caveat itself.
            note += "\nnumber of trees behind each clade unknown: 100% may rest on one tree"
            warnings.warn(
                "consensus tree drawn from `support` alone: how many trees stand behind each "
                "clade is unknown, and the figure may differ from the Newick string. Pass "
                "clades=result.values['consensus_clades'] (re-run older results to get it)",
                UserWarning,
                stacklevel=2,
            )
    else:
        given = {frozenset(map(str, c["members"])): float(c["support"]) for c in clades}
        if unknown := sorted(frozenset().union(*given) - set(leaves)):
            raise ValueError(f"clades name documents that are not among the leaves: {unknown}")
        tree = select_compatible_clades(given)
        if len(tree) < len(given):
            raise ValueError("clades contradict each other, so they do not form a tree")

    children = nest_clades(tree)
    line: dict[str, Any] = {"color": "#333", "linewidth": 0.9, "solid_capstyle": "projecting"}
    order: list[str] = []  # leaves from top to bottom
    # One entry per internal node: (depth, y, [(depth, y) of its children], support or None).
    nodes: list[tuple[int, float, list[tuple[int, float]], float | None]] = []

    def place(clade: frozenset[str] | None) -> tuple[int, float]:
        members = frozenset(leaves) if clade is None else clade
        below = [place(c) for c in children[clade]]
        for leaf in sorted(members.difference(*children[clade])):
            below.append((0, float(len(order))))
            order.append(leaf)
        depth = 1 + max(d for d, _ in below)
        y = (below[0][1] + below[-1][1]) / 2
        nodes.append((depth, y, below, None if clade is None else tree[clade]))
        return depth, y

    levels, _ = place(None)

    # Rows and nesting levels keep a fixed size, so a large corpus gives a larger figure
    # instead of overlapping names.
    base_width, base_height = figure_size("one_and_half")
    label_width = 0.075 * max(len(leaf) for leaf in order)
    fig, ax = plt.subplots(
        figsize=(
            max(base_width, 0.5 * levels + label_width + 0.6),
            max(base_height, 0.16 * len(order) + 0.9),
        )
    )
    for depth, y, below, freq in nodes:
        ys = [child_y for _, child_y in below]
        ax.plot([-depth, -depth], [min(ys), max(ys)], **line)
        for child_depth, child_y in below:
            ax.plot([-depth, -child_depth], [child_y, child_y], **line)
        if freq is not None and freq >= min_support_annotate:
            ax.annotate(
                f"{round(freq * 100)}%",
                (-depth, y),
                xytext=(-2, 1.5),
                textcoords="offset points",
                ha="right",
                va="bottom",
                fontsize=7,
                color="#444",
            )
    ax.set_xlim(-levels - 0.05, 0)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.yaxis.tick_right()
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel(note, fontsize=7)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_rolling_delta(
    table: pd.DataFrame,
    *,
    title: str | None = None,
    x_axis: str = "window_start_token",
) -> Figure:
    """Render the rolling-delta time-series for one or more target documents.

    Expects the table emitted by RollingDelta: one row per (doc_id, window),
    with a `nearest_author` column and `distance_<author>` columns. Produces
    one subplot per `doc_id`; each subplot shows one distance line per author
    and shades the strip where each author wins the window.
    """
    if table.empty:
        raise ValueError("plot_rolling_delta needs at least one window")
    if x_axis not in table.columns:
        raise ValueError(f"x_axis {x_axis!r} not in table columns: {list(table.columns)}")
    distance_cols = [c for c in table.columns if c.startswith("distance_")]
    if not distance_cols:
        raise ValueError("table has no `distance_<author>` columns")
    authors = [c.removeprefix("distance_") for c in distance_cols]
    palette = sns.color_palette(n_colors=len(authors))
    color_for = dict(zip(authors, palette, strict=True))

    doc_ids = list(dict.fromkeys(table["doc_id"]))
    n = len(doc_ids)
    fig, axes = plt.subplots(
        n, 1, figsize=figure_size("one_and_half" if n == 1 else "double"), sharex=False
    )
    axes_iter = axes if isinstance(axes, np.ndarray) else np.array([axes])

    for ax, doc_id in zip(axes_iter, doc_ids, strict=True):
        sub = table[table["doc_id"] == doc_id].sort_values(x_axis)
        x = sub[x_axis].to_numpy()
        for author, dcol in zip(authors, distance_cols, strict=True):
            ax.plot(x, sub[dcol].to_numpy(), label=author, color=color_for[author], lw=1.2)
        # Highlight winning author per window with a thin coloured strip on the bottom.
        # Each window's strip runs to the start of the next one.
        starts = x.astype(float)
        if len(starts) > 1:
            step = float(np.median(np.diff(starts)))
        elif x_axis == "window_start_token" and "window_end_token" in sub.columns:
            step = float(sub["window_end_token"].iloc[0]) - starts[0]
        else:
            step = 1.0
        ends = np.append(starts[1:], starts[-1] + step)
        for start, end, winner in zip(starts, ends, sub["nearest_author"], strict=True):
            ax.axvspan(
                start,
                end,
                ymin=0,
                ymax=0.04,
                color=color_for.get(winner, "#888"),
                alpha=0.55,
                lw=0,
            )
        ax.set_title(str(doc_id), fontsize=9)
        ax.set_ylabel("delta distance")
        ax.legend(fontsize=7, loc="upper right")
    axes_iter[-1].set_xlabel(x_axis.replace("_", " "))
    fig.suptitle(title or "Rolling delta")
    fig.tight_layout()
    return fig


def plot_posterior_heatmap(
    proba: np.ndarray,
    document_ids: list[str],
    classes: list[str],
    *,
    title: str = "Posterior probability",
    cmap: str = "magma",
    annot: bool | None = None,
) -> Figure:
    """Render an (n_docs, n_classes) posterior-probability matrix as a heatmap.

    Used by the Bayesian attribution branch to expose how confident the
    classifier is in its top-1 pick: rows of nearly equal probability mean
    the doc is genuinely ambiguous; rows dominated by one class mean a
    confident attribution. `annot` defaults to True for small matrices and
    False once the grid gets too dense to label cleanly.
    """
    proba = np.asarray(proba, dtype=float)
    if proba.ndim != 2:
        raise ValueError(f"proba must be 2-D (n_docs, n_classes); got shape {proba.shape}")
    if proba.shape[0] != len(document_ids):
        raise ValueError(
            f"proba rows ({proba.shape[0]}) != len(document_ids) ({len(document_ids)})"
        )
    if proba.shape[1] != len(classes):
        raise ValueError(f"proba columns ({proba.shape[1]}) != len(classes) ({len(classes)})")
    if annot is None:
        annot = proba.size <= 80

    fig, ax = plt.subplots(figsize=figure_size("one_and_half"))
    sns.heatmap(
        proba,
        xticklabels=classes,
        yticklabels=document_ids,
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        annot=annot,
        fmt=".2f" if annot else "",
        cbar_kws={"label": "P(author | doc)"},
        ax=ax,
    )
    ax.set_xlabel("author")
    ax.set_ylabel("document")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_pca_biplot(
    coordinates: np.ndarray,
    loadings: np.ndarray,
    feature_names: list[str],
    *,
    labels: list[str] | None = None,
    groups: list[str] | None = None,
    top_n: int = 15,
    explained_variance_ratio: np.ndarray | None = None,
    title: str = "PCA biplot",
) -> Figure:
    """Render a PCA biplot: document scatter in PC1/PC2 + top-N loading vectors.

    Parameters
    ----------
    coordinates : (n_docs, >=2) array
        Document coordinates in principal-component space.
    loadings : (n_components, n_features) array
        sklearn's `PCA.components_`. Only the first two rows are used.
    feature_names : list[str]
        Names of the original features (one per loading column). Used to
        label the top-N loading arrows.
    top_n : int
        Number of loading vectors to overlay (largest by L2 norm in the
        PC1/PC2 plane). Lower this when the plot becomes unreadable.
    explained_variance_ratio : np.ndarray | None
        If supplied, axis labels report `PC1 (xx.x%)` / `PC2 (xx.x%)`.
    """
    if coordinates.ndim != 2 or coordinates.shape[1] < 2:
        raise ValueError(f"coordinates must be (n_docs, >=2); got shape {coordinates.shape}")
    if loadings.ndim != 2 or loadings.shape[0] < 2:
        raise ValueError(
            f"loadings must be (n_components>=2, n_features); got shape {loadings.shape}"
        )
    if loadings.shape[1] != len(feature_names):
        raise ValueError(
            f"loadings columns ({loadings.shape[1]}) != len(feature_names) ({len(feature_names)})"
        )

    fig, ax = plt.subplots(figsize=figure_size("one_and_half"))

    if groups is not None:
        unique = sorted(set(groups))
        palette = sns.color_palette(n_colors=len(unique))
        for i, g in enumerate(unique):
            mask = np.array([gg == g for gg in groups])
            ax.scatter(coordinates[mask, 0], coordinates[mask, 1], label=g, color=palette[i], s=40)
        ax.legend(fontsize=7, loc="upper left")
    else:
        ax.scatter(coordinates[:, 0], coordinates[:, 1], s=40)
    if labels is not None:
        for i, label in enumerate(labels):
            ax.annotate(label, (coordinates[i, 0], coordinates[i, 1]), fontsize=6, alpha=0.7)

    # Pick top-N loadings by L2 norm in PC1/PC2 plane and scale them so the longest
    # arrow spans 90% of the smaller axis half-range.
    plane = loadings[:2]  # shape (2, n_features)
    norms = np.linalg.norm(plane, axis=0)
    top_idx = np.argsort(norms)[::-1][: min(top_n, plane.shape[1])]
    half_range = min(
        np.ptp(coordinates[:, 0]) / 2,
        np.ptp(coordinates[:, 1]) / 2,
    )
    scale = (0.9 * half_range) / norms[top_idx[0]] if norms[top_idx[0]] > 0 else 1.0
    for i in top_idx:
        x = scale * plane[0, i]
        y = scale * plane[1, i]
        ax.arrow(
            0,
            0,
            x,
            y,
            color="#a83232",
            head_width=0.02 * half_range,
            head_length=0.04 * half_range,
            length_includes_head=True,
            alpha=0.85,
            lw=0.8,
        )
        ax.annotate(
            feature_names[i],
            (x, y),
            fontsize=7,
            color="#7a1f1f",
            xytext=(3, 3),
            textcoords="offset points",
        )

    if explained_variance_ratio is not None and len(explained_variance_ratio) >= 2:
        ax.set_xlabel(f"PC1 ({100 * float(explained_variance_ratio[0]):.1f}%)")
        ax.set_ylabel(f"PC2 ({100 * float(explained_variance_ratio[1]):.1f}%)")
    else:
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    ax.axhline(0, color="grey", lw=0.5, alpha=0.4)
    ax.axvline(0, color="grey", lw=0.5, alpha=0.4)
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_reliability_diagram(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    *,
    classes: np.ndarray | None = None,
    n_bins: int = 10,
    title: str | None = None,
) -> Figure:
    """Reliability diagram + confidence histogram for a probabilistic classifier.

    Top panel: per-bin observed accuracy vs mean predicted confidence with a
    diagonal "perfect calibration" reference. Bars below the diagonal mean
    over-confident predictions; above means under-confident. Bottom panel:
    histogram of per-prediction confidence to surface bin sparsity.
    """
    from bitig.metrics.calibration import (
        brier_score,
        calibration_curve,
        expected_calibration_error,
    )

    curve = calibration_curve(y_true, y_proba, classes=classes, n_bins=n_bins)
    ece = expected_calibration_error(y_true, y_proba, classes=classes, n_bins=n_bins)
    brier = brier_score(y_true, y_proba, classes=classes)

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=figure_size("one_and_half"),
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True,
    )
    width = curve.bin_edges[1] - curve.bin_edges[0]
    has_data = curve.counts > 0
    ax_top.bar(
        curve.bin_centers[has_data],
        curve.accuracy[has_data],
        width=width * 0.9,
        edgecolor="#222",
        color="#4f81bd",
        alpha=0.85,
        label="observed accuracy",
    )
    ax_top.plot([0, 1], [0, 1], "--", color="grey", lw=1, alpha=0.7, label="perfect")
    ax_top.set_xlim(0, 1)
    ax_top.set_ylim(0, 1.05)
    ax_top.set_ylabel("accuracy")
    ax_top.legend(loc="upper left", fontsize=7)
    ax_top.set_title(title or f"Reliability diagram (ECE={ece:.3f}, Brier={brier:.3f})")

    ax_bot.bar(
        curve.bin_centers,
        curve.counts,
        width=width * 0.9,
        color="#888",
        alpha=0.7,
    )
    ax_bot.set_xlabel("predicted confidence")
    ax_bot.set_ylabel("count")
    fig.tight_layout()
    return fig


def plot_imposters_scores(
    table: pd.DataFrame,
    *,
    threshold: float = 0.5,
    title: str | None = None,
) -> Figure:
    """Render General Imposters verification scores as a bar chart.

    Expects the table emitted by GeneralImposters: one row per target with
    `target_id`, `candidate`, and `score` columns. Bars are coloured by the
    decision (verified vs rejected at `threshold`); a horizontal cutoff line
    marks the threshold.
    """
    if table.empty:
        raise ValueError("plot_imposters_scores needs at least one target")
    required = {"target_id", "score"}
    if not required.issubset(table.columns):
        raise ValueError(f"table missing required columns: {required - set(table.columns)}")

    sub = table.sort_values("score", ascending=False)
    colors = ["#1f7a4d" if s >= threshold else "#a83232" for s in sub["score"]]
    fig, ax = plt.subplots(figsize=figure_size("one_and_half"))
    ax.bar(sub["target_id"].astype(str), sub["score"].to_numpy(), color=colors)
    ax.axhline(threshold, color="grey", lw=1, ls="--", alpha=0.7)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("verification score")
    ax.set_xlabel("target")
    if len(sub) > 6:
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    candidate = str(sub["candidate"].iloc[0]) if "candidate" in sub.columns else "candidate"
    ax.set_title(title or f"General Imposters: target vs {candidate!r}")
    fig.tight_layout()
    return fig


def _shared_label(words: list[str], *, max_words: int, width: int = 20) -> str:
    """Wrap the words at one point into a small text block; the strongest come first."""
    text = ", ".join(words[:max_words])
    if len(words) > max_words:
        text += f", +{len(words) - max_words} more"
    return textwrap.fill(text, width=width, break_long_words=False, break_on_hyphens=False)


def plot_zeta(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    *,
    label_a: str = "group A",
    label_b: str = "group B",
    title: str | None = None,
) -> Figure:
    df = pd.concat([df_a.assign(side=label_a), df_b.assign(side=label_b)])
    fig, ax = plt.subplots(figsize=figure_size("one_and_half"))
    for side, marker, color in [(label_a, "o", "#1f77b4"), (label_b, "s", "#d62728")]:
        sub = df[df["side"] == side]
        ax.scatter(sub["prop_a"], sub["prop_b"], marker=marker, color=color, label=side)
        # With few documents many words share a point: one label per point, not one per word.
        # Labels grow towards the diagonal so that they stay inside the axes; the more points
        # there are, the fewer words each label can show without covering its neighbours.
        points = sub.groupby(["prop_a", "prop_b"], sort=False)["word"]
        for (prop_a, prop_b), words in points:
            below = prop_a > prop_b
            ax.annotate(
                _shared_label(list(words), max_words=max(1, 45 // points.ngroups)),
                (prop_a, prop_b),
                xytext=(-4, 4) if below else (4, -4),
                textcoords="offset points",
                ha="right" if below else "left",
                va="bottom" if below else "top",
                fontsize=6,
            )
    ax.plot([0, 1], [0, 1], "--", color="grey", alpha=0.3)
    ax.set_xlabel(f"proportion in {label_a}")
    ax.set_ylabel(f"proportion in {label_b}")
    ax.set_title(title or f"Zeta preference: {label_a} vs {label_b}")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig
