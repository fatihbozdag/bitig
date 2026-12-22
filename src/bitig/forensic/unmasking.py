"""Authorship verification with Unmasking (Koppel & Schler 2004; Koppel, Schler &
Bonchek-Dokow 2007).

Unmasking asks how easily two long texts can be told apart, and how much of that ease rests on
a few features:

1. Cut the questioned and the known text into chunks of ``chunk_size`` words.
2. If one side has more chunks, discard a random surplus, so that both sides have the same
   number. Repeat this ``n_resamples`` times and average the results.
3. In each cross-validation fold, train a linear classifier (Q chunks against K chunks), measure
   its accuracy on the held-out chunks, remove the features it relied on most, and repeat.
   The classifier that decides which features are removed is trained without the held-out
   chunks. The feature list and its scaling are built, without the labels, on all chunks of
   the draw.

``accuracy_mean``, the mean of the accuracy curve, is the main score. **Low** means hard to tell
apart, so more same-author-like. It is not a verdict: genre, topic and text length move it too,
so it has to be read against known same-author and different-author pairs of similar genre and
length. bitig ships no threshold.

Designed for long texts: below 5,000 words on the shorter side ``verify`` refuses to run unless
``allow_short=True``, and below 10,000 words it warns.

References
----------
Koppel, M., & Schler, J. (2004). Authorship verification as a one-class classification
    problem. Proceedings of ICML 2004, 489-495.
Koppel, M., Schler, J., & Bonchek-Dokow, E. (2007). Measuring differentiability: Unmasking
    pseudonymous authors. Journal of Machine Learning Research, 8, 1261-1276.
"""

from __future__ import annotations

import warnings
from collections import Counter

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from bitig.corpus import Corpus, Document
from bitig.features.base import BaseFeatureExtractor
from bitig.result import Result

MIN_WORDS = 5_000
"""Shorter sides are refused unless ``allow_short=True``."""
ADVISED_WORDS = 10_000
"""Shorter sides give a warning."""


def _chunk_text(text: str, *, chunk_size: int, id_prefix: str) -> list[Document]:
    """Split ``text`` into Documents of ``chunk_size`` whitespace-separated words each.

    A trailing remainder of at least half a chunk becomes its own (shorter) chunk.
    A shorter remainder is merged into the previous chunk: kept on its own, a
    1-word tail counted as a full sample toward ``min_chunks_per_class`` and was
    trivially separable, distorting the accuracy curve (audit 2026-09-26 P2).
    """
    words = text.split()
    groups = [words[i : i + chunk_size] for i in range(0, len(words), chunk_size)]
    if len(groups) > 1 and len(groups[-1]) < chunk_size / 2:
        tail = groups.pop()
        groups[-1] = groups[-1] + tail
    return [
        Document(
            id=f"{id_prefix}_{i}",
            text=" ".join(chunk_words),
            metadata={"source_prefix": id_prefix},
        )
        for i, chunk_words in enumerate(groups)
        if chunk_words
    ]


def _normalise_to_corpus(
    obj: Corpus | Document | str, *, id_prefix: str, chunk_size: int
) -> list[Document]:
    """Convert any of the accepted input types into a list of chunk Documents."""
    if isinstance(obj, Corpus):
        all_chunks = []
        for i, doc in enumerate(obj.documents):
            all_chunks.extend(
                _chunk_text(doc.text, chunk_size=chunk_size, id_prefix=f"{id_prefix}_d{i}")
            )
        return all_chunks
    if isinstance(obj, Document):
        return _chunk_text(obj.text, chunk_size=chunk_size, id_prefix=id_prefix)
    if isinstance(obj, str):
        return _chunk_text(obj, chunk_size=chunk_size, id_prefix=id_prefix)
    raise TypeError(f"questioned/known must be Corpus, Document, or str; got {type(obj).__name__}")


def _unmask_fold(
    X: np.ndarray,  # noqa: N803 (sklearn convention)
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    *,
    n_rounds: int,
    n_eliminate: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Unmask one cross-validation fold, learning from the training rows only.

    Returns a (measured points, test rows) array of correct predictions, and the columns removed
    after each point. Stops early when a further removal would leave no features.
    """
    active = np.arange(X.shape[1])
    correct: list[np.ndarray] = []
    removed: list[np.ndarray] = []
    while len(correct) <= n_rounds and len(active) > 2 * n_eliminate:
        clf = SVC(kernel="linear").fit(X[np.ix_(train, active)], y[train])
        correct.append(clf.predict(X[np.ix_(test, active)]) == y[test])
        # The n_eliminate strongest features of each side: the most negative and the most
        # positive weights.
        order = np.argsort(clf.coef_.ravel(), kind="stable")
        drop = np.r_[order[:n_eliminate], order[-n_eliminate:]]
        removed.append(active[drop])
        active = np.delete(active, drop)
    return np.array(correct), removed


class Unmasking:
    """Unmasking for authorship verification, as in Koppel, Schler & Bonchek-Dokow (2007).

    The defaults are the published settings; use them with the 250 most frequent words
    (``MFWExtractor(n=250, scale="zscore", lowercase=True)``).

    Parameters
    ----------
    chunk_size : int
        Words per chunk. A document shorter than this becomes one short chunk, which tends to
        lower the score; ``verify`` then warns. Join short texts first.
    n_rounds : int
        Number of elimination rounds. Accuracy is measured before the first removal and after
        each round, so the curve has ``n_rounds + 1`` points.
    n_eliminate : int
        Features removed per side in each round: the N that point most strongly to Q and the N
        that point most strongly to K, so 2 * N per round.
    n_folds : int
        Cross-validation folds. Lowered to the number of chunks used per side if that is smaller.
    n_resamples : int
        Number of balanced draws. Each draw takes as many chunks from each side as the shorter
        side has, builds the features on them anew and makes new folds; the curves are averaged.
    min_chunks_per_class : int
        Minimum chunks required on each side.
    allow_short : bool
        Run even if the shorter side has fewer than 5,000 words. The result then carries a
        warning, and ``params["allow_short"]`` is True.
    seed : int
        Seed for the draws and the folds.

    Examples
    --------
    >>> from bitig.features import MFWExtractor
    >>> from bitig.forensic import Unmasking
    >>> result = Unmasking(seed=42).verify(
    ...     questioned=questioned_text,
    ...     known=known_text,
    ...     extractor=MFWExtractor(n=250, scale="zscore", lowercase=True),
    ... )
    >>> result.values["accuracy_mean"]  # low = hard to tell apart; compare with known pairs
    >>> result.values["accuracy_curve"]  # 11 points
    """

    def __init__(
        self,
        *,
        chunk_size: int = 500,
        n_rounds: int = 10,
        n_eliminate: int = 3,
        n_folds: int = 10,
        n_resamples: int = 5,
        min_chunks_per_class: int = 3,
        allow_short: bool = False,
        seed: int = 42,
    ) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")
        if n_rounds < 1:
            raise ValueError("n_rounds must be >= 1")
        if n_eliminate < 1:
            raise ValueError("n_eliminate must be >= 1")
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        if n_resamples < 1:
            raise ValueError("n_resamples must be >= 1")
        if min_chunks_per_class < 2:
            raise ValueError("min_chunks_per_class must be >= 2")
        self.chunk_size = chunk_size
        self.n_rounds = n_rounds
        self.n_eliminate = n_eliminate
        self.n_folds = n_folds
        self.n_resamples = n_resamples
        self.min_chunks_per_class = min_chunks_per_class
        self.allow_short = allow_short
        self.seed = seed

    def verify(
        self,
        *,
        questioned: Corpus | Document | str,
        known: Corpus | Document | str,
        extractor: BaseFeatureExtractor,
    ) -> Result:
        """Run Unmasking and return the accuracy curve and its summary numbers.

        Parameters
        ----------
        questioned : Corpus, Document, or str
            The questioned text.
        known : Corpus, Document, or str
            The candidate author's known text.
        extractor : BaseFeatureExtractor
            Any bitig feature extractor; use one that scales its features, such as
            ``scale="zscore"``. A copy is fitted on the chunks of each balanced draw, so the
            object passed in is not changed. A language-dependent extractor (such as
            ``FunctionWordExtractor``) uses the language of the Corpus input(s); with str
            and Document inputs only, that is ``"en"``.

        Raises
        ------
        ValueError
            If ``questioned`` and ``known`` are Corpus objects of different languages, if the
            shorter side has fewer than 5,000 words (unless ``allow_short=True``), if either side
            has fewer than ``min_chunks_per_class`` chunks, or if the extractor gives no more
            than ``2 * n_eliminate`` features.

        Returns
        -------
        Result
            ``values`` holds:

            - ``accuracy_mean``: mean of the curve, the main score. Low = more same-author-like.
              For :class:`~bitig.forensic.CalibratedScorer`, use ``1 - accuracy_mean``, so that
              higher means more same-author-like.
            - ``accuracy_curve``: cross-validated accuracy before removal and after each round.
              Both sides have the same number of chunks, so guessing gives about 0.5.
            - ``accuracy_initial``, ``accuracy_final``: first and last point of the curve.
            - ``accuracy_drop``: initial minus final, descriptive only.
            - ``curve_sd_over_resamples``: standard deviation of each point over the draws.
            - ``n_rounds_measured``: elimination rounds with a measured accuracy. Less than
              ``n_rounds`` if the features ran out; the curve then stops there.
            - ``n_q_words``, ``n_k_words``, ``n_q_chunks``, ``n_k_chunks``,
              ``n_chunks_used_per_side``.
            - ``elimination_counts``: for each round, in how many of the
              ``n_folds * n_resamples`` fold models each feature was removed.
            - ``warnings``: the warnings of this comparison, also given as ``UserWarning``.
        """
        languages = {c.language for c in (questioned, known) if isinstance(c, Corpus)}
        if len(languages) > 1:
            raise ValueError(
                f"questioned and known have different languages {sorted(languages)}; "
                "Unmasking compares texts in one language"
            )
        language = languages.pop() if languages else "en"

        q_chunks = _normalise_to_corpus(questioned, id_prefix="Q", chunk_size=self.chunk_size)
        k_chunks = _normalise_to_corpus(known, id_prefix="K", chunk_size=self.chunk_size)
        n_q_words, n_k_words = (
            sum(len(c.text.split()) for c in chunks) for chunks in (q_chunks, k_chunks)
        )

        shorter = min(n_q_words, n_k_words)
        if shorter < MIN_WORDS and not self.allow_short:
            raise ValueError(
                f"the shorter side has {shorter:,} words (questioned {n_q_words:,}, known "
                f"{n_k_words:,}); Unmasking needs at least {MIN_WORDS:,} on each side. Its "
                "results on shorter texts are too often wrong; allow_short=True runs it anyway."
            )
        for side, chunks in (("questioned", q_chunks), ("known", k_chunks)):
            if len(chunks) < self.min_chunks_per_class:
                raise ValueError(
                    f"{side} yielded only {len(chunks)} chunk(s); Unmasking needs at least "
                    f"min_chunks_per_class={self.min_chunks_per_class}. Reduce chunk_size or "
                    "supply a longer document."
                )

        # Kept under 200 characters each: reports leave out longer texts.
        notes: list[str] = []
        if shorter < MIN_WORDS:
            notes.append(
                f"The shorter side has {shorter:,} words, below the minimum of {MIN_WORDS:,}; "
                "run only because allow_short=True. Do not base a decision on this result."
            )
        elif shorter < ADVISED_WORDS:
            notes.append(
                f"The shorter side has {shorter:,} words; below {ADVISED_WORDS:,} Unmasking is "
                "exploratory only and often wrong."
            )

        n_short_docs = [
            sum(0 < len(d.text.split()) < self.chunk_size for d in side.documents)
            if isinstance(side, Corpus)
            else 0
            for side in (questioned, known)
        ]
        if any(n_short_docs):
            notes.append(
                f"Documents shorter than chunk_size={self.chunk_size}: {n_short_docs[0]} questioned, "
                f"{n_short_docs[1]} known. Such short chunks tend to lower the score (more "
                "same-author-like); join them first."
            )

        n_used = min(len(q_chunks), len(k_chunks))
        folds = min(self.n_folds, n_used)
        y = np.repeat([1, 0], n_used)
        rng = np.random.default_rng(self.seed)
        extractor_copy = clone(extractor)
        n_features: list[int] = []
        curves: list[np.ndarray] = []
        eliminated: list[Counter[str]] = [Counter() for _ in range(self.n_rounds)]
        for _ in range(self.n_resamples):
            drawn = [
                chunks[i]
                for chunks in (q_chunks, k_chunks)
                for i in rng.permutation(len(chunks))[:n_used]
            ]
            fm = extractor_copy.fit_transform(Corpus(documents=drawn, language=language))
            if fm.n_features <= 2 * self.n_eliminate:
                raise ValueError(
                    f"the extractor gave {fm.n_features} feature(s); Unmasking needs more than "
                    f"2 * n_eliminate = {2 * self.n_eliminate}"
                )
            n_features.append(fm.n_features)
            cv = StratifiedKFold(folds, shuffle=True, random_state=int(rng.integers(2**31)))
            correct = []
            for train, test in cv.split(fm.X, y):
                fold_correct, removed = _unmask_fold(
                    fm.X, y, train, test, n_rounds=self.n_rounds, n_eliminate=self.n_eliminate
                )
                correct.append(fold_correct)
                for counts, columns in zip(eliminated, removed, strict=False):
                    counts.update(fm.feature_names[j] for j in columns)
            curves.append(np.hstack(correct).mean(axis=1))

        # The draws can differ in their number of features: keep the points all of them reached.
        n_points = min(len(c) for c in curves)
        stacked = np.array([c[:n_points] for c in curves])
        curve = stacked.mean(axis=0)
        if n_points <= self.n_rounds:
            notes.append(
                f"The features ran out after {n_points - 1} of {self.n_rounds} rounds; the curve "
                "stops there and its mean is not comparable with that of a full curve."
            )
        for note in notes:
            warnings.warn(f"unmasking: {note}", UserWarning, stacklevel=2)

        return Result(
            method_name="unmasking",
            params={
                "procedure": "ks2007",
                "classifier": "linear_svm",
                "chunk_size": self.chunk_size,
                "n_rounds": self.n_rounds,
                "n_eliminate": self.n_eliminate,
                "n_folds": folds,
                "n_resamples": self.n_resamples,
                "allow_short": self.allow_short,
                "seed": self.seed,
                "extractor": type(extractor).__name__,
                "n_features_initial": min(n_features),
            },
            values={
                "accuracy_mean": float(curve.mean()),
                "accuracy_curve": curve.tolist(),
                "accuracy_initial": float(curve[0]),
                "accuracy_final": float(curve[-1]),
                "accuracy_drop": float(curve[0] - curve[-1]),
                "curve_sd_over_resamples": stacked.std(axis=0).tolist(),
                "n_rounds_measured": n_points - 1,
                "n_q_words": n_q_words,
                "n_k_words": n_k_words,
                "n_q_chunks": len(q_chunks),
                "n_k_chunks": len(k_chunks),
                "n_chunks_used_per_side": n_used,
                "elimination_counts": [
                    dict(counts.most_common()) for counts in eliminated[: n_points - 1]
                ],
                "warnings": notes,
            },
        )
