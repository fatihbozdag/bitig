"""Corpus-level General Imposters: document counts do not decide the score."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import pytest

from bitig.corpus import Corpus, Document
from bitig.methods import imposters
from bitig.methods.imposters import GeneralImposters

_WORDS = np.array([f"w{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(300)])
_PROFILE = 1 / np.arange(1, 301)


def _text(rng: np.random.Generator, profile: np.ndarray, n: int) -> str:
    return " ".join(rng.choice(_WORDS, n, p=profile / profile.sum()))


def _corpus(counts: dict[str, int], *, seed: int, spread: float = 0.0, words: int = 600) -> Corpus:
    """``spread`` = 0: every text, the questioned one included, has the same word distribution."""
    rng = np.random.default_rng(seed)
    docs = []
    for author, n in counts.items():
        profile = _PROFILE * np.exp(rng.normal(0, spread, _PROFILE.size))
        docs += [
            Document(
                id=f"{author}{i}", text=_text(rng, profile, words), metadata={"author": author}
            )
            for i in range(n)
        ]
    docs += [Document(id=q, text=_text(rng, _PROFILE, words), metadata={}) for q in ("Q1", "Q2")]
    return Corpus(documents=docs)


def _run(corpus: Corpus, **kwargs: Any) -> Any:
    options = {"target_ids": ["Q1", "Q2"], "candidate": "A", "group_by": "author", "n_iter": 40}
    return GeneralImposters(**{**options, **kwargs}).fit_transform(corpus)


def _spy_counts(monkeypatch: pytest.MonkeyPatch) -> list[Counter[str]]:
    seen: list[Counter[str]] = []

    class Spy(imposters.DELTA_VARIANTS["burrows"]):  # type: ignore[misc]
        def fit(self, x: Any, y: Any) -> Any:
            seen.append(Counter(str(a) for a in y))
            return super().fit(x, y)

    monkeypatch.setitem(imposters.DELTA_VARIANTS, "burrows", Spy)
    return seen


@pytest.mark.filterwarnings("ignore:general_imposters")
@pytest.mark.parametrize(("n_candidate", "n_impostor"), [(8, 1), (1, 8)])
def test_unequal_counts_leave_the_mean_null_score_at_chance(
    n_candidate: int, n_impostor: int
) -> None:
    """Without author differences the mean was 0.97 (8 vs 1 documents) or 0.01 (1 vs 8)."""
    counts = {"A": n_candidate, **dict.fromkeys("BCDE", n_impostor)}
    scores: list[float] = []
    for seed in range(20):
        values = _run(_corpus(counts, seed=seed)).values
        scores += values["scores"].values()
    assert values["chance"] == pytest.approx(1 / 3)
    assert abs(np.mean(scores) - values["chance"]) < 0.12


def test_each_iteration_uses_the_smallest_count_among_the_authors_it_compares(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts = {"A": 5, "B": 2, "C": 3, "D": 7, "E": 4}
    seen = _spy_counts(monkeypatch)
    with pytest.warns(UserWarning, match="draws the same number"):
        values = _run(_corpus(counts, seed=0)).values
    assert len(seen) == 80
    for used in seen:
        assert set(used.values()) == {min(counts[a] for a in used)}
        assert "A" in used and len(used) == 3
    drawn = {next(iter(used.values())) for used in seen}
    assert drawn == {2, 3, 4}
    assert values["documents_drawn_per_author"] == {"min": 2, "max": 4}
    assert values["training_documents_per_author"] == counts


@pytest.mark.filterwarnings("ignore:general_imposters")
def test_unequal_counts_are_reproducible_for_a_seed() -> None:
    corpus = _corpus({"A": 6, "B": 2, "C": 3, "D": 4}, seed=1, spread=0.3)
    first = _run(corpus, seed=5).values
    assert _run(corpus, seed=5).values == first
    assert _run(corpus, seed=6).values["scores"] != first["scores"]


def test_equal_counts_draw_nothing_and_keep_their_scores(monkeypatch: pytest.MonkeyPatch) -> None:
    corpus = _corpus({"A": 3, "B": 3, "C": 3, "D": 3}, seed=2, spread=0.3)
    # Scores from before the draw was introduced.
    assert _run(corpus).values["scores"] == {"Q1": 0.65, "Q2": 0.1}
    assert _run(corpus, base_delta="cosine", seed=7).values["scores"] == {"Q1": 0.825, "Q2": 0.25}
    seen = _spy_counts(monkeypatch)
    values = _run(corpus).values
    assert all(set(used.values()) == {3} for used in seen)
    assert "documents_drawn_per_author" not in values


@pytest.mark.filterwarnings("ignore:general_imposters")
@pytest.mark.parametrize(("n_candidate", "n_impostor"), [(12, 2), (2, 12)])
def test_cosine_is_not_measured_from_the_largest_author(n_candidate: int, n_impostor: int) -> None:
    """The mean of all training documents lies near the author with the most of them.

    Measured from there, unrelated texts scored far below chance for a candidate with many
    documents and far above it for one with few.
    """
    counts = {"A": n_candidate, **dict.fromkeys("BCDE", n_impostor)}
    scores: list[float] = []
    for seed in range(25):
        corpus = _corpus(counts, seed=seed, spread=0.8)
        values = _run(corpus, base_delta="cosine").values
        scores += values["scores"].values()
    assert abs(np.mean(scores) - values["chance"]) < 0.15
