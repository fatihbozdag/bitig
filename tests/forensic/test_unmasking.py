"""Tests for the Unmasking authorship-verification method (Koppel, Schler & Bonchek-Dokow 2007)."""

from __future__ import annotations

import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from bitig.corpus import Corpus, Document
from bitig.features import MFWExtractor
from bitig.forensic.unmasking import Unmasking, _unmask_fold
from bitig.report import build_forensic_report
from bitig.result import Result

# Most tests use short texts; the ones about the warnings catch them with pytest.warns.
pytestmark = pytest.mark.filterwarnings("ignore:unmasking:UserWarning")


def _make_vocab(size: int) -> list[str]:
    """Letter-only tokens (MFWExtractor's regex excludes digits)."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    vocab = []
    for i in range(size):
        a, b = divmod(i, len(letters))
        vocab.append(letters[a] + letters[b])
    return vocab


def _sample_text(
    profile: np.ndarray, vocab: list[str], n_words: int, rng: np.random.Generator
) -> str:
    toks = rng.choice(vocab, size=n_words, p=profile).tolist()
    return " ".join(toks)


def _two_profile_texts(
    seed: int = 0, n_words: int = 3000, vocab_size: int = 60
) -> tuple[str, str, str]:
    """Build three long texts: two from profile A (same-author-ish) and one from profile B.

    Profile A concentrates mass on the first half of the vocabulary; profile B on the
    second half. The split makes MFW features for Q_same vs K look similar and for Q_diff
    vs K look distinct.
    """
    rng = np.random.default_rng(seed)
    vocab = _make_vocab(vocab_size)
    half = vocab_size // 2
    profile_a = np.zeros(vocab_size)
    profile_a[:half] = rng.dirichlet(np.ones(half) * 0.5) * 0.9
    profile_a[half:] = rng.dirichlet(np.ones(vocab_size - half) * 0.5) * 0.1
    profile_a /= profile_a.sum()
    profile_b = np.zeros(vocab_size)
    profile_b[half:] = rng.dirichlet(np.ones(vocab_size - half) * 0.5) * 0.9
    profile_b[:half] = rng.dirichlet(np.ones(half) * 0.5) * 0.1
    profile_b /= profile_b.sum()
    q_same = _sample_text(profile_a, vocab, n_words, rng)
    q_diff = _sample_text(profile_b, vocab, n_words, rng)
    k = _sample_text(profile_a, vocab, n_words, rng)
    return q_same, q_diff, k


class TestUnmaskingDiscrimination:
    def test_different_author_initial_accuracy_higher_than_same_author(self) -> None:
        """On disjoint-profile synthetic data, the round-0 classifier easily separates Q
        from K when they come from different profiles (initial accuracy near 1.0), and
        struggles when Q and K come from the same profile (initial accuracy near 0.5).
        This is a robust invariant across seeds."""
        q_same, q_diff, k = _two_profile_texts(seed=0, n_words=4000, vocab_size=50)
        unmasking = Unmasking(
            allow_short=True, chunk_size=400, n_rounds=4, n_eliminate=2, n_folds=4, seed=42
        )
        extractor = MFWExtractor(n=30, scale="zscore", lowercase=True)

        r_same = unmasking.verify(questioned=q_same, known=k, extractor=extractor)
        r_diff = unmasking.verify(questioned=q_diff, known=k, extractor=extractor)

        assert r_diff.values["accuracy_initial"] > r_same.values["accuracy_initial"] + 0.2

    def test_two_sources_score_higher_than_one(self) -> None:
        q_same, q_diff, k = _two_profile_texts(seed=0, n_words=4000, vocab_size=50)
        unmasking = Unmasking(
            allow_short=True, chunk_size=400, n_rounds=4, n_eliminate=2, n_folds=4
        )
        extractor = MFWExtractor(n=30, scale="zscore", lowercase=True)
        same = unmasking.verify(questioned=q_same, known=k, extractor=extractor)
        diff = unmasking.verify(questioned=q_diff, known=k, extractor=extractor)
        assert diff.values["accuracy_mean"] > same.values["accuracy_mean"] + 0.2

    def test_removal_lowers_the_accuracy_when_few_words_carry_the_difference(self) -> None:
        """Two sources that differ in four words only: the curve starts high and falls to chance."""
        vocab = _make_vocab(60)
        base = np.ones(60)
        q_profile, k_profile = base.copy(), base.copy()
        q_profile[:2] = k_profile[2:4] = 4.0
        rng = np.random.default_rng(0)
        q = _sample_text(q_profile / q_profile.sum(), vocab, 6000, rng)
        k = _sample_text(k_profile / k_profile.sum(), vocab, 6000, rng)
        result = Unmasking(chunk_size=300, n_rounds=4, n_eliminate=2).verify(
            questioned=q, known=k, extractor=MFWExtractor(n=60, lowercase=True)
        )
        assert result.values["accuracy_initial"] > 0.95
        assert result.values["accuracy_final"] < 0.7
        assert set(result.values["elimination_counts"][0]) == {"aa", "ab", "ac", "ad"}

    def test_curve_has_one_point_before_removal_and_one_per_round(self) -> None:
        q, _, k = _two_profile_texts(seed=1)
        unmasking = Unmasking(
            allow_short=True, chunk_size=400, n_rounds=5, n_eliminate=2, n_folds=3, seed=0
        )
        values = unmasking.verify(
            questioned=q, known=k, extractor=MFWExtractor(n=30, lowercase=True, scale="zscore")
        ).values
        assert len(values["accuracy_curve"]) == len(values["curve_sd_over_resamples"]) == 6
        assert values["n_rounds_measured"] == len(values["elimination_counts"]) == 5
        # 3 folds x 5 draws, 4 features each.
        assert [sum(c.values()) for c in values["elimination_counts"]] == [60] * 5


def _one_source(rng: np.random.Generator, n_words: int) -> str:
    vocab = _make_vocab(300)
    weights = 1 / np.arange(1, 301)
    return _sample_text(weights / weights.sum(), vocab, n_words, rng)


class TestUnmaskingIsAnHonestAccuracy:
    def test_one_source_stays_near_chance_in_every_round(self) -> None:
        """Choosing the removed words on all chunks drove the curve far below 50 %."""
        curves = []
        for seed in range(6):
            rng = np.random.default_rng(seed)
            result = Unmasking(seed=seed).verify(
                questioned=_one_source(rng, 10_000),
                known=_one_source(rng, 10_000),
                extractor=MFWExtractor(n=250, lowercase=True),
            )
            curves.append(result.values["accuracy_curve"])
        assert np.all(np.abs(np.mean(curves, axis=0) - 0.5) < 0.12)

    def test_unequal_lengths_stay_near_chance(self) -> None:
        """5 against 50 chunks: always answering "known" was counted as 91 % correct."""
        means = []
        for seed in range(6):
            rng = np.random.default_rng(seed)
            values = (
                Unmasking(seed=seed, n_rounds=5)
                .verify(
                    questioned=_one_source(rng, 5_000),
                    known=_one_source(rng, 50_000),
                    extractor=MFWExtractor(n=250, lowercase=True),
                )
                .values
            )
            assert (values["n_q_chunks"], values["n_k_chunks"]) == (10, 100)
            assert values["n_chunks_used_per_side"] == 10
            means.append(values["accuracy_mean"])
        assert abs(np.mean(means) - 0.5) < 0.12

    def test_held_out_chunks_do_not_decide_what_a_fold_removes(self) -> None:
        rng = np.random.default_rng(0)
        X = rng.normal(size=(20, 40))
        y = np.repeat([1, 0], 10)
        train, test = np.arange(2, 20), np.arange(2)
        kwargs = {"n_rounds": 4, "n_eliminate": 3}
        _, before = _unmask_fold(X, y, train, test, **kwargs)
        X[test] += 100.0
        y[test] = 0
        _, after = _unmask_fold(X, y, train, test, **kwargs)
        np.testing.assert_array_equal(before, after)

    def test_matches_a_plain_version_of_the_2007_procedure(self) -> None:
        """Equal chunk counts and leave-one-pair-out folds of the same draw, written out."""
        q, _, k = _two_profile_texts(seed=4, n_words=2000)
        result = Unmasking(
            allow_short=True, chunk_size=400, n_rounds=3, n_eliminate=2, n_resamples=1, seed=0
        ).verify(questioned=q, known=k, extractor=MFWExtractor(n=40, lowercase=True))

        rng = np.random.default_rng(0)
        texts = [
            chunks[i]
            for chunks in (
                [" ".join(t.split()[s : s + 400]) for s in range(0, 2000, 400)] for t in (q, k)
            )
            for i in rng.permutation(5)
        ]
        words = Counter(" ".join(texts).split())
        vocab = sorted(words, key=lambda w: (-words[w], w))[:40]
        freq = np.array([[t.split().count(w) / 400 for w in vocab] for t in texts])
        z = (freq - freq.mean(axis=0)) / freq.std(axis=0)
        y = np.array([1] * 5 + [0] * 5)
        folds = StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(2**31)))
        hits = np.zeros(4)
        for train, test in folds.split(z, y):
            left = list(range(40))
            for point in range(4):
                svm = SVC(kernel="linear").fit(z[train][:, left], y[train])
                hits[point] += np.sum(svm.predict(z[test][:, left]) == y[test])
                ranked = sorted(zip(svm.coef_[0], left, strict=True))
                gone = {j for _, j in ranked[:2] + ranked[-2:]}
                left = [j for j in left if j not in gone]
        assert result.values["accuracy_curve"] == pytest.approx(list(hits / 10))

    def test_features_run_out(self) -> None:
        q, _, k = _two_profile_texts(seed=5)
        with pytest.warns(UserWarning, match="features ran out after 2 of 10 rounds"):
            result = Unmasking(allow_short=True, chunk_size=400, n_folds=3).verify(
                questioned=q, known=k, extractor=MFWExtractor(n=20, lowercase=True)
            )
        # Measured with 20, 14 and 8 words; removing six of 8 would leave two.
        assert len(result.values["accuracy_curve"]) == 3
        assert result.values["n_rounds_measured"] == len(result.values["elimination_counts"]) == 2
        with pytest.raises(ValueError, match=r"gave 6 feature\(s\)"):
            Unmasking(allow_short=True, chunk_size=400).verify(
                questioned=q, known=k, extractor=MFWExtractor(n=6, lowercase=True)
            )


class TestUnmaskingLengthRule:
    @staticmethod
    def _verify(n_words: int, **kwargs: Any) -> Result:
        rng = np.random.default_rng(0)
        return Unmasking(n_rounds=1, n_folds=2, n_resamples=1, **kwargs).verify(
            questioned=_one_source(rng, n_words),
            known=_one_source(rng, 10_000),
            extractor=MFWExtractor(n=20, lowercase=True),
        )

    def test_under_5000_words_is_refused_unless_overridden(self) -> None:
        with pytest.raises(ValueError, match=r"shorter side has 4,999 words.*allow_short=True"):
            self._verify(4_999)
        with pytest.warns(UserWarning, match="below the minimum of 5,000"):
            result = self._verify(4_999, allow_short=True)
        assert result.params["allow_short"] is True
        assert "allow_short=True" in result.values["warnings"][0]
        assert len(result.values["warnings"][0]) <= 200  # reports leave out longer texts

    @pytest.mark.parametrize("n_words", [5_000, 9_999])
    def test_under_10000_words_warns(self, n_words: int) -> None:
        with pytest.warns(UserWarning, match="exploratory only"):
            result = self._verify(n_words)
        assert result.params["allow_short"] is False
        assert result.values["n_q_words"] == n_words
        assert len(result.values["warnings"]) == 1

    def test_10000_words_run_without_a_warning(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert self._verify(10_000).values["warnings"] == []

    def test_documents_shorter_than_a_chunk_warn(self) -> None:
        """100 texts of 100 words pass the length rule, but their short chunks lower the score."""
        rng = np.random.default_rng(0)
        words = _one_source(rng, 10_000).split()

        def corpus(size: int) -> Corpus:
            texts = [" ".join(words[i : i + size]) for i in range(0, 10_000, size)]
            return Corpus(documents=[Document(id=str(i), text=t) for i, t in enumerate(texts)])

        unmasking = Unmasking(n_rounds=1, n_folds=2, n_resamples=1)
        extractor = MFWExtractor(n=20, lowercase=True)
        known = " ".join(words)
        with pytest.warns(UserWarning, match=r"chunk_size=500: 100 questioned, 0 known\."):
            result = unmasking.verify(questioned=corpus(100), known=known, extractor=extractor)
        assert len(result.values["warnings"]) == 1
        assert len(result.values["warnings"][0]) <= 200  # reports leave out longer texts
        # A 250-word tail of a longer document is not a short document.
        for size in (500, 1250):
            result = unmasking.verify(questioned=corpus(size), known=known, extractor=extractor)
            assert result.values["warnings"] == []


class TestUnmaskingReproducibility:
    def test_same_seed_produces_identical_curve(self) -> None:
        q, _, k = _two_profile_texts(seed=2)
        extractor = MFWExtractor(n=20, scale="zscore", lowercase=True)
        params = {"chunk_size": 400, "n_rounds": 4, "n_eliminate": 2, "n_folds": 3}
        a = Unmasking(seed=7, allow_short=True, **params).verify(
            questioned=q, known=k, extractor=extractor
        )
        b = Unmasking(seed=7, allow_short=True, **params).verify(
            questioned=q, known=k, extractor=extractor
        )
        assert a.values == b.values

    def test_swapping_the_sides_gives_nearly_the_same_mean(self) -> None:
        q, _, k = _two_profile_texts(seed=2, n_words=8000)
        extractor = MFWExtractor(n=50, lowercase=True)
        unmasking = Unmasking(chunk_size=400, n_rounds=4)
        a = unmasking.verify(questioned=q, known=k, extractor=extractor)
        b = unmasking.verify(questioned=k, known=q, extractor=extractor)
        assert a.values["accuracy_mean"] == pytest.approx(b.values["accuracy_mean"], abs=0.05)

    def test_the_extractor_passed_in_is_not_changed(self) -> None:
        q, _, k = _two_profile_texts(seed=2)
        fitted = MFWExtractor(n=5, lowercase=True)
        fitted.fit(Corpus(documents=[Document(id="other", text="some other text entirely")]))
        vocabulary = list(fitted._vocabulary)
        Unmasking(allow_short=True, chunk_size=400, n_eliminate=1).verify(
            questioned=q, known=k, extractor=fitted
        )
        assert fitted._vocabulary == vocabulary


class TestUnmaskingResultContract:
    def test_result_carries_full_provenance(self) -> None:
        q, _, k = _two_profile_texts(seed=3)
        unmasking = Unmasking(
            allow_short=True, chunk_size=400, n_rounds=3, n_eliminate=2, n_folds=3, seed=1
        )
        extractor = MFWExtractor(n=15, scale="zscore", lowercase=True)
        result = unmasking.verify(questioned=q, known=k, extractor=extractor)
        assert result.method_name == "unmasking"
        for key in (
            "chunk_size",
            "n_rounds",
            "n_eliminate",
            "n_folds",
            "seed",
            "extractor",
            "n_features_initial",
            "n_resamples",
            "classifier",
            "allow_short",
        ):
            assert key in result.params
        for key in (
            "accuracy_curve",
            "accuracy_drop",
            "accuracy_initial",
            "accuracy_final",
            "n_q_chunks",
            "n_k_chunks",
            "accuracy_mean",
            "curve_sd_over_resamples",
            "n_rounds_measured",
            "n_q_words",
            "n_k_words",
            "n_chunks_used_per_side",
            "elimination_counts",
            "warnings",
        ):
            assert key in result.values
        assert result.params["procedure"] == "ks2007"
        # Basic invariants.
        curve = result.values["accuracy_curve"]
        assert all(0.0 <= x <= 1.0 for x in curve)
        assert result.values["accuracy_initial"] == curve[0]
        assert result.values["accuracy_final"] == curve[-1]
        assert result.values["accuracy_drop"] == curve[0] - curve[-1]
        assert result.values["accuracy_mean"] == pytest.approx(np.mean(curve))


class TestUnmaskingInputValidation:
    def test_too_few_chunks_raises(self) -> None:
        short_text = "a b c d e"  # 5 words → 1 chunk at chunk_size=500
        unmasking = Unmasking(chunk_size=500, min_chunks_per_class=3, allow_short=True)
        extractor = MFWExtractor(n=5, scale="zscore", lowercase=True)
        with pytest.raises(ValueError, match="at least"):
            unmasking.verify(questioned=short_text, known="x y z " * 1000, extractor=extractor)

    def test_rejects_non_text_input(self) -> None:
        unmasking = Unmasking()
        extractor = MFWExtractor(n=5, scale="zscore", lowercase=True)
        with pytest.raises(TypeError, match="Corpus, Document, or str"):
            unmasking.verify(questioned=42, known="a b c", extractor=extractor)  # type: ignore[arg-type]

    def test_invalid_constructor_args(self) -> None:
        with pytest.raises(ValueError, match="chunk_size"):
            Unmasking(chunk_size=0)
        with pytest.raises(ValueError, match="n_rounds"):
            Unmasking(n_rounds=0)
        with pytest.raises(ValueError, match="n_eliminate"):
            Unmasking(n_eliminate=0)
        with pytest.raises(ValueError, match="n_folds"):
            Unmasking(n_folds=1)
        with pytest.raises(ValueError, match="n_resamples"):
            Unmasking(n_resamples=0)
        with pytest.raises(ValueError, match="min_chunks_per_class"):
            Unmasking(min_chunks_per_class=1)


class TestUnmaskingInputFormats:
    """verify() should accept raw str, Document, or Corpus inputs symmetrically."""

    def test_corpus_input_chunks_each_document_separately(self) -> None:
        # Two 2000-word documents → ~8 chunks at chunk_size=500.
        rng = np.random.default_rng(0)
        vocab = _make_vocab(40)
        profile = rng.dirichlet(np.ones(40) * 0.5)
        text_a = " ".join(rng.choice(vocab, size=2000, p=profile).tolist())
        text_b = " ".join(rng.choice(vocab, size=2000, p=profile).tolist())
        corpus = Corpus(
            documents=[
                Document(id="a", text=text_a),
                Document(id="b", text=text_b),
            ]
        )
        unmasking = Unmasking(
            allow_short=True, chunk_size=500, n_rounds=3, n_eliminate=2, n_folds=3, seed=0
        )
        extractor = MFWExtractor(n=15, scale="zscore", lowercase=True)
        long_known = " ".join(rng.choice(vocab, size=2000, p=profile).tolist())
        result = unmasking.verify(questioned=corpus, known=long_known, extractor=extractor)
        # Each 2000-word doc yields 4 chunks -> 8 total.
        assert result.values["n_q_chunks"] == 8


def test_short_tail_is_merged_not_a_sample() -> None:
    """1001 words / chunk 500 gave chunks [500, 500, 1]; the 1-word tail counted
    toward min_chunks_per_class (audit 2026-09-26 P2)."""
    from bitig.forensic.unmasking import _chunk_text

    text = " ".join(f"w{i}" for i in range(1001))
    assert [len(d.text.split()) for d in _chunk_text(text, chunk_size=500, id_prefix="Q")] == [
        500,
        501,
    ]
    text = " ".join(f"w{i}" for i in range(1300))  # tail of 300 >= half a chunk: kept
    assert [len(d.text.split()) for d in _chunk_text(text, chunk_size=500, id_prefix="Q")] == [
        500,
        500,
        300,
    ]


def test_the_forensic_report_shows_the_score_and_the_warning(tmp_path: Path) -> None:
    q, _, k = _two_profile_texts(seed=6)
    Unmasking(allow_short=True, chunk_size=400, n_rounds=2).verify(
        questioned=q, known=k, extractor=MFWExtractor(n=40, lowercase=True)
    ).save(tmp_path / "unmasking")
    report = build_forensic_report(tmp_path, output=tmp_path / "report.html")
    html = report.read_text(encoding="utf-8")
    assert "<td>accuracy_mean</td>" in html
    assert "below the minimum of 5,000" in html
