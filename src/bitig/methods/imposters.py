"""General Imposters -- Koppel & Winter (2014) / Seidman (2013) verification.

Each iteration draws TWO independent random samples: a subset of MFW features
*and* a subset of impostor authors from the pool. In that random feature
subspace the target is assigned to the nearest of the candidate plus the
sampled impostors; the candidate "wins" the iteration if it is nearest. The
aggregate score is the win fraction in [0, 1].

Sampling the impostors per iteration (rather than always comparing against the
whole author set) is the defining feature of *General* Impostors. The candidate
must be nearer than every one of the ``m`` sampled impostors, so under no
signal it wins with probability ``chance == 1/(1+m)`` when every author has the
same number of training documents. With unequal numbers that does not hold: a
centroid averaged over many documents is less noisy than one built from few, so
the document counts alone move the win rate away from ``chance`` (with
``burrows``, toward the author with more documents). ``fit_transform`` warns in
that case and records the counts on the Result. The default
``m = ceil(sqrt(pool))`` follows Kestemont et al. (2016) and bitig's
``forensic.verify.GeneralImpostors``; the earlier default of one impostor put
chance at 0.5 and the 0.5 threshold exactly on it, so unrelated authors were
"verified" about half the time (audit 2026-09-26 N-P1.10). ``chance`` is
reported on the Result so the score is always read against it, and the
``verified`` threshold must lie above it (default: halfway from chance to 1).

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
        all of them, so ``chance == 1/(1+impostor_n)`` (reported on the Result;
        holds for equal numbers of training documents per author).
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
        a screening aid, not an evidential conclusion. Stored on Result.values
        so downstream code can re-decide.
    seed : int
        Seed for the per-iteration feature subsample.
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

        # `chance` and the default threshold assume equally noisy centroids, which
        # needs the same number of training documents for every author.
        n_docs_per_author = dict(sorted(Counter(str(a) for a in y_train.tolist()).items()))
        unbalanced = len(set(n_docs_per_author.values())) > 1
        if unbalanced:
            warnings.warn(
                "general_imposters: authors have different numbers of training documents "
                f"({n_docs_per_author}); the score then depends on these counts and `chance` "
                "is not the no-signal win rate",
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
                keep = {self.candidate, *(str(a) for a in sampled)}
                mask = np.array([str(a) in keep for a in y_train])
                clf = delta_cls()
                clf.fit(x_train[mask][:, cols], y_train[mask])
                # decision_function returns -distance; argmax => nearest centroid.
                neg_dists = clf.decision_function(tgt[cols].reshape(1, -1))[0]
                if str(clf.classes_[int(np.argmax(neg_dists))]) == self.candidate:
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
                **({"training_documents_per_author": n_docs_per_author} if unbalanced else {}),
            },
            tables=[table],
        )
