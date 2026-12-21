"""Extractor contracts: sklearn cloning, parameter validation, and fast paths that must not
change any value."""

from __future__ import annotations

import math
import random
import unicodedata
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone

from bitig.corpus import Corpus, Document
from bitig.features import (
    CharNgramExtractor,
    DependencyBigramExtractor,
    FunctionWordExtractor,
    LexicalDiversityExtractor,
    MFWExtractor,
    PosNgramExtractor,
    PunctuationExtractor,
    ReadabilityExtractor,
    SentenceLengthExtractor,
    WordNgramExtractor,
    embeddings,
)
from bitig.features import mfw as mfw_module
from bitig.features.lexical_diversity import _hdd, _mattr
from bitig.plumbing.textnorm import fold_lower

_TEXTS = (
    "The cat sat on the mat, and the dog barked at the cat.",
    "İstanbul'da güzel bir gün; için İÇİN ığdır IĞDIR.",  # noqa: RUF001
    "",
    "A dog and a cat and a bird sat. The bird sang!",
    "12 34 ... !!",
)


def _corpus(*texts: str, language: str = "en") -> Corpus:
    return Corpus(
        documents=[Document(id=f"d{i}", text=t) for i, t in enumerate(texts)], language=language
    )


# --- cloning -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "extractor",
    [
        MFWExtractor(),
        MFWExtractor(n=5, min_df=2, max_df=0.9, scale="l1", lowercase=True),
        CharNgramExtractor(),
        CharNgramExtractor(n=[2, 3], include_boundaries=True, scale="l2", max_features=9),
        WordNgramExtractor(),
        WordNgramExtractor(n=(1, 2), lowercase=True, scale="zscore", max_features=9),
        FunctionWordExtractor(),
        FunctionWordExtractor(wordlist=["the", "a"], language="en", scale="zscore"),
        LexicalDiversityExtractor(),
        LexicalDiversityExtractor(indices=["ttr", "mattr"]),
        ReadabilityExtractor(),
        ReadabilityExtractor(["flesch"], language="en"),
        PunctuationExtractor(),
        PosNgramExtractor(),
        PosNgramExtractor(n=1, tagset="fine", spacy_model="m", cache_dir="c"),
        DependencyBigramExtractor(),
        DependencyBigramExtractor(spacy_model="m", cache_dir="c", lowercase=False),
        SentenceLengthExtractor(),
        SentenceLengthExtractor(spacy_model="m", cache_dir="c"),
    ],
    ids=lambda ex: repr(ex),
)
def test_every_extractor_can_be_cloned(extractor) -> None:
    assert clone(extractor).get_params() == extractor.get_params()


@pytest.mark.parametrize(
    "cls", [embeddings.SentenceEmbeddingExtractor, embeddings.ContextualEmbeddingExtractor]
)
def test_embedding_extractors_can_be_cloned(cls, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embeddings, "_sentence_transformers_available", True)
    ex = cls(model="m", language="de", device="cpu")
    assert clone(ex).get_params() == ex.get_params()


def test_german_sentence_embedding_default(monkeypatch: pytest.MonkeyPatch) -> None:
    # deepset/gbert-base-sts, the earlier default, cannot be downloaded from the Hub.
    monkeypatch.setattr(embeddings, "_sentence_transformers_available", True)
    ex = embeddings.SentenceEmbeddingExtractor()
    ex._resolve_model(_corpus("x", language="de"))
    assert ex.model == "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"


def test_indices_list_and_tuple_share_a_provenance_hash() -> None:
    corpus = _corpus(_TEXTS[0], _TEXTS[3])
    as_list = LexicalDiversityExtractor(["ttr", "yules_k"]).fit_transform(corpus)
    as_tuple = LexicalDiversityExtractor(("ttr", "yules_k")).fit_transform(corpus)
    assert as_list.provenance_hash == as_tuple.provenance_hash
    assert as_list.feature_names == as_tuple.feature_names == ["ttr", "yules_k"]


# --- n-gram ranges -----------------------------------------------------------------------


@pytest.mark.parametrize("cls", [CharNgramExtractor, WordNgramExtractor])
def test_ngram_range_as_a_list_equals_the_tuple(cls) -> None:
    corpus = _corpus(*_TEXTS)
    from_list = cls(n=[1, 2]).fit_transform(corpus)
    from_tuple = cls(n=(1, 2)).fit_transform(corpus)
    assert from_list.feature_names == from_tuple.feature_names
    np.testing.assert_array_equal(from_list.X, from_tuple.X)
    assert from_list.provenance_hash == from_tuple.provenance_hash


@pytest.mark.parametrize("cls", [CharNgramExtractor, WordNgramExtractor])
@pytest.mark.parametrize("n", [[1], [1, 2, 3], "23", None])
def test_malformed_ngram_range_is_rejected(cls, n) -> None:
    with pytest.raises(ValueError, match=r"n must be an int or a \[min, max\] pair"):
        cls(n=n).fit(_corpus(*_TEXTS))


# --- unknown option values ---------------------------------------------------------------


@pytest.mark.parametrize(
    "cls", [MFWExtractor, CharNgramExtractor, WordNgramExtractor, FunctionWordExtractor]
)
@pytest.mark.parametrize("scale", ["z-score", "L1", None])
def test_unknown_scale_is_rejected(cls, scale) -> None:
    extractor = cls(scale=scale)  # construction stays unchecked, as sklearn requires
    with pytest.raises(ValueError, match="scale must be one of") as exc:
        extractor.fit(_corpus(*_TEXTS))
    for allowed in ("none", "zscore", "l1", "l2"):
        assert repr(allowed) in str(exc.value)


def test_unknown_tagset_is_rejected(tmp_path: Path) -> None:
    ex = PosNgramExtractor(tagset="universal", cache_dir=tmp_path)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"tagset must be one of \['coarse', 'fine'\]"):
        ex.fit(_corpus("The cat sat."))


# --- language codes ----------------------------------------------------------------------


@pytest.mark.parametrize("cls", [ReadabilityExtractor, FunctionWordExtractor])
def test_language_code_is_case_insensitive(cls) -> None:
    text = "Die Katze schläft auf dem Sofa. Der Hund bellt und die Nachbarn sind wach."
    expected = cls(language="de").fit_transform(_corpus(text))
    for upper in (
        cls(language="DE").fit_transform(_corpus(text)),
        cls().fit_transform(_corpus(text, language="DE")),
    ):
        assert upper.feature_names == expected.feature_names
        np.testing.assert_array_equal(upper.X, expected.X)


def test_uppercase_english_still_checks_for_cmudict(monkeypatch: pytest.MonkeyPatch) -> None:
    import nltk

    def missing(_name: str) -> None:
        raise LookupError

    monkeypatch.setattr(nltk.data, "find", missing)
    with pytest.raises(RuntimeError, match="cmudict"):
        ReadabilityExtractor(language="EN").fit(_corpus("Hello there."))


# --- spaCy pipeline reuse ----------------------------------------------------------------


@pytest.mark.parametrize(
    "cls", [PosNgramExtractor, DependencyBigramExtractor, SentenceLengthExtractor]
)
def test_set_params_rebuilds_the_spacy_pipeline(cls, tmp_path: Path) -> None:
    ex = cls(spacy_model="m1", cache_dir=tmp_path / "a")
    first = ex._pipe()
    assert ex._pipe() is first  # unchanged parameters keep the loaded pipeline

    ex.set_params(spacy_model="m2")
    second = ex._pipe()
    assert second.model == "m2"

    ex.set_params(cache_dir=str(tmp_path / "b"))
    assert ex._pipe().cache.directory == tmp_path / "b"


# --- fast paths give the plain definition's values ---------------------------------------


def _fold_lower_reference(text: str) -> str:
    folded = unicodedata.normalize("NFC", text.lower())
    return "".join(ch for ch in folded if not unicodedata.combining(ch))


def test_fold_lower_matches_the_definition_on_every_code_point() -> None:
    for cp in range(0x110000):
        ch = chr(cp)
        assert fold_lower(ch) == _fold_lower_reference(ch), hex(cp)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("HELLO World", "hello world"),
        ("İstanbul", "istanbul"),
        ("IĞDIR", "iğdir"),
        ("E\u0301cole", "école"),
        ("\u212aelvin", "kelvin"),  # KELVIN SIGN lowercases to ASCII k
        ("e\u0331", "e"),
        ("", ""),
    ],
)
def test_fold_lower_examples(text: str, expected: str) -> None:
    assert fold_lower(text) == expected == _fold_lower_reference(text)


@pytest.mark.parametrize("lowercase", [False, True])
def test_mfw_zscore_equals_the_direct_formula(lowercase: bool) -> None:
    corpus = _corpus(*_TEXTS)
    ex = MFWExtractor(n=12, scale="zscore", lowercase=lowercase)
    fm = ex.fit_transform(corpus)
    tokens = [ex.tokenise(t) for t in _TEXTS]
    rel = np.array(
        [[toks.count(w) / (len(toks) or 1) for w in fm.feature_names] for toks in tokens]
    )
    sd = rel.std(axis=0, ddof=0)
    sd[sd == 0] = 1.0
    np.testing.assert_array_equal(fm.X, (rel - rel.mean(axis=0)) / sd)

    raw = MFWExtractor(n=12, scale="none", lowercase=lowercase).fit_transform(corpus)
    np.testing.assert_array_equal(
        raw.X, np.array([[toks.count(w) for w in raw.feature_names] for toks in tokens], float)
    )


def test_mfw_refit_replaces_the_column_index() -> None:
    ex = MFWExtractor(n=3, scale="none", lowercase=True)
    ex.fit(_corpus("alpha alpha beta"))
    fm = ex.fit_transform(_corpus("beta beta gamma"))
    assert fm.feature_names == ["beta", "gamma"]
    np.testing.assert_array_equal(fm.X, [[2.0, 1.0]])


def test_mfw_tokenises_each_document_once_per_fit_and_once_per_transform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    original = mfw_module._tokenise

    def counting(text: str, lowercase: bool) -> list[str]:
        calls.append(text)
        return original(text, lowercase)

    monkeypatch.setattr(mfw_module, "_tokenise", counting)
    MFWExtractor(n=5).fit_transform(_corpus(*_TEXTS))
    assert Counter(calls) == dict.fromkeys(_TEXTS, 2)


def _mattr_reference(tokens: list[str], window: int = 100) -> float:
    if len(tokens) < window:
        return len(set(tokens)) / len(tokens) if tokens else 0.0
    return float(
        np.mean(
            [len(set(tokens[i : i + window])) / window for i in range(len(tokens) - window + 1)]
        )
    )


def _hdd_reference(tokens: list[str], sample: int = 42) -> float:
    n = len(tokens)
    if n < sample:
        return math.nan
    total = 0.0
    for f in Counter(tokens).values():
        p_none = comb(n - f, sample) / comb(n, sample) if sample <= n - f else 0.0
        total += (1 - p_none) / sample
    return total


@pytest.mark.parametrize("length", [0, 1, 41, 42, 43, 99, 100, 101, 1500])
@pytest.mark.parametrize("vocabulary", [1, 30, 5000])
def test_mattr_and_hdd_are_bit_identical_to_the_definition(length: int, vocabulary: int) -> None:
    rng = random.Random(length * 10_007 + vocabulary)
    tokens = [f"w{int(vocabulary * rng.random() ** 2)}" for _ in range(length)]
    np.testing.assert_array_equal(_mattr(tokens), _mattr_reference(tokens))
    np.testing.assert_array_equal(_hdd(tokens), _hdd_reference(tokens))


@pytest.mark.parametrize("cls", [CharNgramExtractor, WordNgramExtractor])
def test_ngram_fit_builds_the_dense_matrix_only_for_zscore(
    cls, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scipy.sparse import csr_matrix

    dense: list[tuple[int, ...]] = []
    original = csr_matrix.toarray

    def recording(self, *args, **kwargs):
        dense.append(self.shape)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(csr_matrix, "toarray", recording)
    corpus = _corpus(*_TEXTS)
    for scale, expected in (("none", 0), ("l1", 0), ("l2", 0), ("zscore", 1)):
        dense.clear()
        cls(scale=scale, max_features=8).fit(corpus)
        assert len(dense) == expected, scale


# --- package exports ---------------------------------------------------------------------


def test_embedding_extractors_are_exported_and_fail_clearly_without_the_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import bitig.features as features

    monkeypatch.setattr(embeddings, "_sentence_transformers_available", False)
    for name in ("SentenceEmbeddingExtractor", "ContextualEmbeddingExtractor"):
        assert name in features.__all__
        with pytest.raises(ImportError, match=r"bitig\[embeddings\]"):
            getattr(features, name)()
