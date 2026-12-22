"""Bootstrap consensus trees (Eder 2017).

Iterate MFW bands x replicates -> z-scored MFW -> Ward linkage (Euclidean distances) ->
extract clades. Each replicate subsamples documents, so a tree only shows the clades of the
documents it contains. A clade's support is therefore the fraction of trees **containing all of its
members** in which it appears as a clade (audit 2026-09-26 P2: dividing by every tree,
and counting the whole-subsample root as a clade, misstated support).

Because every clade has its own denominator, two clades above 0.5 can contradict each other:
majority rule alone does not give a tree. The consensus is therefore greedy. Clades with support
strictly greater than ``support_threshold`` (default 0.5) that could have appeared in at least a
tenth of the trees (and in at least two) are taken in descending support, and a clade is kept only
if it is nested in, contains, or is disjoint from every clade kept before it. What remains
unresolved is a polytomy. The tree is emitted as Newick and as ``values["consensus_clades"]``.
"""

from __future__ import annotations

import re
import warnings
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import linkage, to_tree

from bitig.corpus import Corpus
from bitig.features import MFWExtractor
from bitig.plumbing.seeds import derive_rng
from bitig.result import Result


class BootstrapConsensus:
    def __init__(
        self,
        *,
        mfw_bands: list[int],
        replicates: int = 100,
        subsample: float = 0.8,
        support_threshold: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.mfw_bands = list(mfw_bands)
        self.replicates = replicates
        self.subsample = subsample
        self.support_threshold = support_threshold
        if not 0.0 < subsample <= 1.0:
            raise ValueError(f"subsample must be in (0, 1], got {subsample}")
        if not 0.0 <= support_threshold < 1.0:
            raise ValueError(f"support_threshold must be in [0, 1), got {support_threshold}")
        self.seed = seed

    def fit_transform(self, corpus: Corpus) -> Result:
        doc_ids = [d.id for d in corpus.documents]
        n_docs = len(doc_ids)
        if n_docs < 2:
            raise ValueError(
                f"Bootstrap consensus needs at least 2 documents, got {n_docs}. "
                "A consensus tree is undefined for a single document."
            )
        rng = derive_rng(self.seed, "consensus")

        clade_counts: Counter[frozenset[str]] = Counter()
        tree_leaf_sets: list[frozenset[str]] = []
        total_dendrograms = 0

        # Tokenising dominates the run time, and every replicate reuses the same texts,
        # so each document is counted once.
        tokenise = MFWExtractor(lowercase=True).tokenise
        doc_tokens = [Counter(tokenise(d.text)) for d in corpus.documents]

        for band in self.mfw_bands:
            for _ in range(self.replicates):
                idx = rng.choice(n_docs, size=max(2, int(n_docs * self.subsample)), replace=False)
                subsample_ids = [doc_ids[int(i)] for i in idx]

                X = _zscored_mfw([doc_tokens[int(i)] for i in idx], n=band, min_df=2)  # noqa: N806
                if X.shape[1] == 0:
                    continue  # No MFW survived culling; skip this replicate.

                Z = linkage(X, method="ward")  # noqa: N806
                tree = to_tree(Z, rd=False)  # type: ignore[arg-type]

                leaf_set = frozenset(subsample_ids)
                for clade in _extract_clades(tree, subsample_ids):
                    # The root (all leaves of this tree) carries no information.
                    if 2 <= len(clade) < len(leaf_set):
                        clade_counts[frozenset(clade)] += 1
                tree_leaf_sets.append(leaf_set)
                total_dendrograms += 1

        if total_dendrograms == 0:
            raise ValueError("Consensus: no valid dendrograms produced (all bands culled out?)")

        support: dict[frozenset[str], float] = {}
        eligible_trees: dict[frozenset[str], int] = {}
        for members, count in clade_counts.items():
            eligible = sum(1 for leaves in tree_leaf_sets if members <= leaves)
            eligible_trees[members] = eligible
            support[members] = count / eligible
        # A large clade fits into few subsamples, and one that fits into a single tree has
        # support 1.0 by construction; without this floor such clades would be taken first.
        min_eligible = max(2, -(-total_dendrograms // 10))
        majority = {
            clade: s
            for clade, s in support.items()
            if s > self.support_threshold and eligible_trees[clade] >= min_eligible
        }
        if not majority and any(s > self.support_threshold for s in support.values()):
            warnings.warn(
                "bootstrap_consensus: no clade above support_threshold could have appeared in "
                f"at least {min_eligible} of the {total_dendrograms} trees, so the tree is "
                f"unresolved; raise subsample (now {self.subsample:g}) or, if only a few trees "
                "were built, replicates",
                UserWarning,
                stacklevel=2,
            )
        accepted = select_compatible_clades(majority, eligible_trees)
        newick = _build_newick(doc_ids, accepted)

        return Result(
            method_name="bootstrap_consensus",
            params={
                "mfw_bands": self.mfw_bands,
                "replicates": self.replicates,
                "subsample": self.subsample,
                "support_threshold": self.support_threshold,
                "seed": self.seed,
            },
            values={
                "newick": newick,
                "support": {",".join(sorted(c)): s for c, s in support.items()},
                # The clades of the tree above, in the order they were accepted.
                "consensus_clades": [
                    {"members": sorted(c), "support": s, "eligible_trees": eligible_trees[c]}
                    for c, s in accepted.items()
                ],
                "total_dendrograms": total_dendrograms,
                "document_ids": doc_ids,
            },
        )


def _zscored_mfw(doc_tokens: list[Counter[str]], *, n: int, min_df: int) -> np.ndarray:
    """The matrix of ``MFWExtractor(n=n, min_df=min_df, scale="zscore")`` from token counts.

    Kept equal to the extractor (same vocabulary order, same arithmetic) by
    ``tests/methods/test_audit3_methods.py``.
    """
    total: Counter[str] = Counter()
    doc_freq: Counter[str] = Counter()
    for counts in doc_tokens:
        total.update(counts)
        doc_freq.update(counts.keys())
    candidates = [tok for tok in total if doc_freq[tok] >= min_df]
    candidates.sort(key=lambda t: (-total[t], t))
    vocabulary = candidates[:n]

    raw = np.array([[c[tok] for tok in vocabulary] for c in doc_tokens], dtype=float)
    lengths = np.array([c.total() or 1 for c in doc_tokens], dtype=float)
    rel = raw / lengths[:, None]
    stds = rel.std(axis=0, ddof=0)
    stds[stds == 0] = 1.0
    return (rel - rel.mean(axis=0)) / stds  # type: ignore[no-any-return]


def _extract_clades(node: Any, leaf_ids: list[str]) -> list[list[str]]:
    """Return every internal node's leaf-ID set."""
    if node.is_leaf():
        return []
    left = _leaves_of(node.left, leaf_ids)
    right = _leaves_of(node.right, leaf_ids)
    here = left + right
    out = [here]
    out.extend(_extract_clades(node.left, leaf_ids))
    out.extend(_extract_clades(node.right, leaf_ids))
    return out


def _leaves_of(node: Any, leaf_ids: list[str]) -> list[str]:
    if node.is_leaf():
        return [leaf_ids[node.id]]
    return _leaves_of(node.left, leaf_ids) + _leaves_of(node.right, leaf_ids)


def _newick_label(label: str) -> str:
    """Quote a label that contains characters with a meaning in Newick."""
    if re.search(r"[\s()\[\]{}:;,']", label):
        return "'" + label.replace("'", "''") + "'"
    return label


def select_compatible_clades(
    support: Mapping[frozenset[str], float],
    eligible_trees: Mapping[frozenset[str], int] | None = None,
) -> dict[frozenset[str], float]:
    """Take clades in descending support, skipping any that contradicts one already taken.

    Ties go to the clade backed by more eligible trees, then to the larger one, then to the
    first in name order, so the selection does not depend on the order of the input.
    """
    eligible = eligible_trees or {}
    accepted: dict[frozenset[str], float] = {}
    for clade in sorted(
        support, key=lambda c: (-support[c], -eligible.get(c, 0), -len(c), sorted(c))
    ):
        if all(clade <= c or c <= clade or clade.isdisjoint(c) for c in accepted):
            accepted[clade] = support[clade]
    return accepted


def nest_clades(
    clades: Iterable[frozenset[str]],
) -> dict[frozenset[str] | None, list[frozenset[str]]]:
    """Map each clade to the clades directly below it; ``None`` holds those below the root.

    The clades must be mutually compatible (see `select_compatible_clades`). Children are listed
    largest first, then by name.
    """
    ordered = sorted(clades, key=lambda c: (-len(c), sorted(c)))
    children: dict[frozenset[str] | None, list[frozenset[str]]] = {None: []}
    for i, clade in enumerate(ordered):
        # Clades that contain a given clade are nested in each other, so the last one
        # in size order is the smallest and hence the parent.
        parent = next((c for c in reversed(ordered[:i]) if clade < c), None)
        children[parent].append(clade)
        children[clade] = []
    return children


def _build_newick(leaves: list[str], clades_with_support: dict[frozenset[str], float]) -> str:
    """Build a Newick string where internal branches are annotated with support values.

    The clades must be mutually compatible, otherwise a leaf would be written more than once.
    Leaves outside every clade, and clades without a resolved common parent, form a polytomy.
    """
    children = nest_clades(clades_with_support)

    def render(clade: frozenset[str] | None) -> str:
        members = frozenset(leaves) if clade is None else clade
        nested = children[clade]
        parts = [render(c) for c in nested]
        parts += [_newick_label(leaf) for leaf in sorted(members.difference(*nested))]
        label = "" if clade is None else f"{clades_with_support[clade]:.2f}"
        return "(" + ",".join(parts) + ")" + label

    return render(None) + ";"
