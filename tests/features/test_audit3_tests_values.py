"""Hand-computed values for the lexical-diversity indices and the l1 / l2 scalings."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from bitig.corpus import Corpus, Document
from bitig.features import MFWExtractor
from bitig.features.lexical_diversity import _hdd, _herdans_c, _mattr, _simpsons_d, _yules_k
from bitig.features.ngrams import CharNgramExtractor, WordNgramExtractor
from bitig.forensic.char_ngrams import CategorizedCharNgramExtractor

_AAB = ["a", "a", "b"]  # N=3 tokens, V=2 types, sum of squared frequencies 5


def test_yules_k_value() -> None:
    assert _yules_k(_AAB) == pytest.approx(1e4 * (5 - 3) / 9)


def test_simpsons_d_value() -> None:
    # (2*1 + 1*0) / (3*2)
    assert _simpsons_d(_AAB) == pytest.approx(1 / 3)


def test_herdans_c_value() -> None:
    assert _herdans_c(_AAB) == pytest.approx(math.log(2) / math.log(3))


def test_mattr_value() -> None:
    # Windows a a / a b / b c -> 0.5, 1, 1.
    assert _mattr(["a", "a", "b", "c"], window=2) == pytest.approx(2.5 / 3)


def test_hdd_value() -> None:
    # In a sample of 2 of the 3 tokens, "a" always occurs and "b" occurs with probability 2/3.
    assert _hdd(_AAB, sample_size=2) == pytest.approx((1 + 2 / 3) / 2)


@pytest.mark.parametrize(
    "build",
    [
        lambda scale: MFWExtractor(n=20, scale=scale),
        lambda scale: CharNgramExtractor(n=2, scale=scale),
        lambda scale: WordNgramExtractor(n=1, scale=scale),
        lambda scale: CategorizedCharNgramExtractor(n=3, scale=scale),
    ],
    ids=["mfw", "char_ngram", "word_ngram", "categorized_char_ngram"],
)
def test_l1_rows_sum_to_one_and_l2_rows_have_unit_norm(build: Callable[[str], Any]) -> None:
    texts = ("the cat sat on the mat", "a dog ran to the old cat")
    corpus = Corpus(documents=[Document(id=f"d{i}", text=t) for i, t in enumerate(texts)])
    raw = build("none").fit_transform(corpus).X
    l1 = build("l1").fit_transform(corpus).X
    l2 = build("l2").fit_transform(corpus).X
    np.testing.assert_allclose(l1.sum(axis=1), 1.0)
    np.testing.assert_allclose(np.linalg.norm(l2, axis=1), 1.0)
    # Scaling a row must not change its proportions.
    np.testing.assert_allclose(l1 * raw.sum(axis=1, keepdims=True), raw)
    np.testing.assert_allclose(l2 * np.linalg.norm(raw, axis=1, keepdims=True), raw)
