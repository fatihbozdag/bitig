"""General Imposters -- Koppel & Winter (2014) / Seidman (2013) verification.

Each iteration draws TWO independent random samples: a subset of MFW features
*and* a subset of impostor authors from the pool. In that random feature
subspace the target is assigned to the nearest of the candidate plus the
sampled impostors; the candidate "wins" the iteration if it is nearest, with ties
going to the impostors. The aggregate score is the win fraction in [0, 1].

Sampling the impostors per iteration (rather than always comparing against the
whole author set) is the defining feature of *General* Impostors. The candidate
must be nearer than every one of the ``m`` sampled impostors, so under no
signal it wins with probability ``chance == 1/(1+m)``. That needs equally noisy
centroids: one averaged over many documents is less noisy than one built from
few, and with ``burrows`` its author then wins more often whoever wrote the
text. When authors have unequal numbers of training documents, each iteration
therefore also draws the same number of documents for the candidate and every
sampled impostor (the smallest number any of them has) and measures distances
from the mean of the drawn documents, not of all training documents: that mean
lies near the author with the most documents, which moves ``cosine`` (the only
kernel that depends on the origin). ``fit_transform`` then
warns and records the counts and the number drawn on the Result. The cost is
power: one author with a single document reduces every iteration that includes
them to one document per author. The default
``m = ceil(sqrt(pool))`` follows Kestemont et al. (2016) and bitig's
``forensic.verify.GeneralImpostors``; the earlier default of one impostor put
chance at 0.5 and the 0.5 threshold exactly on it, so unrelated authors were
"verified" about half the time (audit 2026-09-26 N-P1.10). ``chance`` is
reported on the Result so the score is always read against it, and the
``verified`` threshold must lie above it (default: halfway from chance to 1).

``chance`` is what unrelated texts score on average only. The
iterations reuse the same few documents, so single scores vary widely around it:
with equal document counts the default threshold still verified roughly 8-18 % of
unrelated authors (measured with 4 impostor authors and 1500-word texts, on
synthetic texts without author differences and on French, German and Spanish
novels). ``verified`` is not a test at the 5 % level.

This is the corpus-level variant (author centroids, its own MFW fit);
:class:`bitig.forensic.verify.GeneralImpostors` is the document-level variant for
precomputed feature matrices. ``tests/forensic/test_gi_parity.py`` checks that
they agree on clear same-author / different-author cases.

The score is an uncalibrated similarity statistic, NOT a likelihood ratio —
turning it into an LR requires a calibration set (see the forensic-domain
pass). This is a *verification* method (one candidate per config), the
complement of the delta runner branch's *attribution*. Targets are excluded
from the MFW vocabulary and z-score statistics so frequencies do not leak.
"""

from __future__ import annotations

import math
import warnings
from collections import Counter

import numpy as np
import pandas as pd

from bitig.corpus import Corpus
from bitig.features.mfw import MFWExtractor
from bitig.methods.delta import DELTA_VARIANTS
from bitig.result import Result


class GeneralImposters:
    """Koppel & Winter (2014) General Imposters verification.

    Parameters
    ----------
    target_ids : list[str]
        Document ids to verify. Each is asked whether it could plausibly be
        written by `candidate`.
    candidate : str
        The alleged author. Must appear in the `group_by` column of the
        training portion of the corpus (i.e., among non-target documents).
    group_by : str
        Metadata column naming the author of each training document.
    n_iter : int
        Number of bootstrap iterations; each samples a feature subset and
        votes on whether the candidate or some imposter is closer.
    feature_frac : float
        Fraction of MFW columns sampled per iteration. The classical GI
        value is 0.5; lower values produce noisier per-iteration votes but
        stabilise the aggregate score.
    impostor_n : int, optional
        Impostors sampled per iteration from the pool (capped at the pool
        size). Default ``ceil(sqrt(pool))``. The candidate must be nearer than
        all of them, so ``chance == 1/(1+impostor_n)`` (reported on the Result).
    base_delta : str
        Distance kernel; one of `burrows`, `cosine`, `argamon_linear`,
        `quadratic`, `eder`, `eder_simple`.
    mfw_n : int
        Top-N MFW vocabulary size (fit on training only).
    lowercase : bool
        Case-fold during tokenisation.
    threshold : float, optional
        Decision cutoff; targets whose score >= threshold are reported as
        verified. Must exceed ``chance`` (``ValueError`` otherwise); default is
        halfway between chance and 1. The score is uncalibrated, so the flag is
        a screening aid, not an evidential conclusion: even with equal document
        counts the default verifies roughly 8-18 % of unrelated authors (see
        the module docstring). Stored on Result.values so downstream code can
        re-decide.
    seed : int
        Seed for the per-iteration draws of features, impostors and (with
        unequal document counts) training documents.
    """

    def __init__(
        self,
        *,
        target_ids: list[str],
        candidate: str,
        group_by: str,
        n_iter: int = 100,
        feature_frac: float = 0.5,
        impostor_n: int | None = None,
        base_delta: str = "burrows",
        mfw_n: int = 200,
        lowercase: bool = True,
        threshold: float | None = None,
        seed: int = 42,
    ) -> None:
        if base_delta not in DELTA_VARIANTS:
            raise ValueError(f"unknown base_delta {base_delta!r} (known: {sorted(DELTA_VARIANTS)})")
        if not target_ids:
            raise ValueError("general_imposters requires at least one target_id")
        if not (0.0 < feature_frac <= 1.0):
            raise ValueError("feature_frac must be in (0, 1]")
        if n_iter < 1:
            raise ValueError("n_iter must be >= 1")
        if impostor_n is not None and impostor_n < 1:
            raise ValueError("impostor_n must be >= 1")
        if threshold is not None and not (0.0 < threshold <= 1.0):
            raise ValueError("threshold must be in (0, 1]")
        self.target_ids = list(target_ids)
        self.candidate = candidate
        self.group_by = group_by
        self.n_iter = int(n_iter)
        self.feature_frac = float(feature_frac)
        self.impostor_n = None if impostor_n is None else int(impostor_n)
        self.base_delta = base_delta
        self.mfw_n = int(mfw_n)
        self.lowercase = lowercase
        self.threshold = None if threshold is None else float(threshold)
        self.seed = int(seed)

    def fit_transform(self, corpus: Corpus) -> Result:
        target_set = set(self.target_ids)
        train_docs = [d for d in corpus.documents if d.id not in target_set]
        target_docs = [d for d in corpus.documents if d.id in target_set]
        if not train_docs:
            raise ValueError(
                "general_imposters needs at least one training document outside target_ids"
            )
        if not target_docs:
            raise ValueError(
                f"none of target_ids {self.target_ids!r} match documents in the corpus"
            )
        # A misspelt questioned document would otherwise stay in the training set.
        missing = sorted(target_set - {d.id for d in target_docs})
        if missing:
            raise ValueError(f"target_ids not found in the corpus: {missing}")

        train_corpus = Corpus(documents=train_docs, language=corpus.language)
        mfw = MFWExtractor(n=self.mfw_n, scale="zscore", lowercase=self.lowercase)
        train_fm = mfw.fit_transform(train_corpus)
        x_train = train_fm.X
        y_train = np.array(train_corpus.metadata_column(self.group_by))
        if any(v is None for v in y_train):
            raise ValueError(f"some training documents lack metadata column {self.group_by!r}")
        authors = sorted({str(a) for a in y_train.tolist()})
        if self.candidate not in authors:
            raise ValueError(f"candidate {self.candidate!r} not in training authors {authors!r}")
        if len(authors) < 2:
            raise ValueError(
                "general_imposters needs at least 2 distinct authors in the training corpus"
            )

        n_docs_per_author = dict(sorted(Counter(str(a) for a in y_train.tolist()).items()))
        unbalanced = len(set(n_docs_per_author.values())) > 1
        if unbalanced:
            warnings.warn(
                "general_imposters: authors have different numbers of training documents "
                f"({n_docs_per_author}); each iteration draws the same number for the candidate "
                "and every sampled impostor (the smallest number any of them has), so that the "
                "counts do not decide the score; the documents left out reduce the power to "
                "recognise the true author",
                UserWarning,
                stacklevel=2,
            )

        # Project each target into the training MFW space (relative frequency
        # by document length, z-scored with training statistics).
        target_vectors = [mfw.project_tokens(mfw.tokenise(doc.text)) for doc in target_docs]

        delta_cls = DELTA_VARIANTS[self.base_delta]
        rng = np.random.default_rng(self.seed)
        n_features = x_train.shape[1]
        k = max(1, round(n_features * self.feature_frac))

        impostors = [a for a in authors if a != self.candidate]
        # Impostors sampled per iteration; the candidate must be nearer than all
        # of them, so the no-signal win rate is 1/(1 + m).
        pool = len(impostors)
        m = (
            min(self.impostor_n, pool)
            if self.impostor_n is not None
            else math.ceil(math.sqrt(pool))
        )
        chance = 1.0 / (1 + m)
        threshold = self.threshold if self.threshold is not None else chance + 0.5 * (1 - chance)
        if threshold <= chance:
            raise ValueError(
                f"threshold {threshold:g} is at or below chance {chance:g} "
                f"({m} impostor(s) per iteration): a 'verified' flag there would "
                "accept unrelated authors"
            )

        labels = np.array([str(a) for a in y_train.tolist()])
        rows_of = {a: np.flatnonzero(labels == a) for a in authors}
        drawn: set[int] = set()

        rows: list[dict[str, object]] = []
        for doc, tgt in zip(target_docs, target_vectors, strict=True):
            wins = 0
            for _ in range(self.n_iter):
                # Two independent randomisations per iteration: a feature
                # subspace AND a fresh impostor subset drawn from the pool
                # (Seidman 2013; Koppel & Winter 2014). Sampling impostors —
                # not always comparing against the whole author set — is what
                # makes this General Impostors and what calibrates the score.
                # Sorted so rank-weighted base deltas (Eder) see columns in
                # frequency order.
                cols = np.sort(rng.choice(n_features, size=k, replace=False))
                sampled = rng.choice(np.asarray(impostors, dtype=object), size=m, replace=False)
                # The same number of documents per author, so that every centroid
                # is equally noisy and `chance` holds. No random number is used
                # for an author whose documents are all needed: scores for equal
                # counts do not depend on this step.
                kept = [rows_of[a] for a in sorted({self.candidate, *(str(a) for a in sampled)})]
                n_drawn = min(len(r) for r in kept)
                drawn.add(n_drawn)
                idx = np.sort(
                    np.concatenate(
                        [
                            r if len(r) == n_drawn else rng.choice(r, size=n_drawn, replace=False)
                            for r in kept
                        ]
                    )
                )
                x_drawn, x_target = x_train[idx][:, cols], tgt[cols]
                if unbalanced:
                    # The z-score origin is the mean of all training documents, so it lies
                    # near the author with the most of them; `cosine` is measured from the
                    # origin, and that author's centroid would be close to noise.
                    centre = x_drawn.mean(axis=0)
                    x_drawn, x_target = x_drawn - centre, x_target - centre
                clf = delta_cls()
                clf.fit(x_drawn, y_train[idx])
                for centroid in clf.centroids_.values():
                    # A centroid at the origin is not exactly 0, and `cosine` would then
                    # take the direction of the rounding error.
                    centroid[np.abs(centroid) < 1e-12] = 0.0
                # decision_function returns -distance; a tie, up to rounding, goes to the
                # impostors, as in forensic.verify.
                neg_dists = clf.decision_function(x_target.reshape(1, -1))[0]
                is_candidate = np.array([str(c) == self.candidate for c in clf.classes_])
                own, best = neg_dists[is_candidate][0], neg_dists[~is_candidate].max()
                if own > best and not math.isclose(own, best, rel_tol=1e-12, abs_tol=1e-12):
                    wins += 1
            score = wins / self.n_iter
            rows.append(
                {
                    "target_id": doc.id,
                    "candidate": self.candidate,
                    "score": float(score),
                    "chance": float(chance),
                    "n_iter": self.n_iter,
                    "n_features_per_iter": int(k),
                    "impostors_per_iter": int(m),
                    "threshold": float(threshold),
                    "verified": bool(score >= threshold),
                }
            )

        table = pd.DataFrame(rows)
        return Result(
            method_name=f"general_imposters_{self.base_delta}",
            params={
                "target_ids": self.target_ids,
                "candidate": self.candidate,
                "group_by": self.group_by,
                "n_iter": self.n_iter,
                "feature_frac": self.feature_frac,
                "impostor_n": m,
                "base_delta": self.base_delta,
                "mfw_n": self.mfw_n,
                "lowercase": self.lowercase,
                "threshold": threshold,
                "seed": self.seed,
            },
            values={
                "candidate": self.candidate,
                "imposters": impostors,
                "threshold": threshold,
                "chance": float(chance),
                "impostors_per_iter": int(m),
                "scores": {row["target_id"]: row["score"] for row in rows},
                **(
                    {
                        "training_documents_per_author": n_docs_per_author,
                        # A range, because the smallest count depends on the impostors
                        # an iteration sampled.
                        "documents_drawn_per_author": {"min": min(drawn), "max": max(drawn)},
                    }
                    if unbalanced
                    else {}
                ),
            },
            tables=[table],
        )
