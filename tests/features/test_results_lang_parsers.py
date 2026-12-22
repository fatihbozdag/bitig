"""The parsing extractors take model and backend from the corpus language."""

from __future__ import annotations

import pickle
import sys
import threading
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import spacy
from sklearn.base import clone
from spacy.language import Language
from spacy.tokens import Doc

from bitig.corpus import Corpus, Document
from bitig.features import (
    DependencyBigramExtractor,
    PosNgramExtractor,
    SentenceLengthExtractor,
)
from bitig.methods.classify import FeatureTransformer
from bitig.preprocess.pipeline import SpacyPipeline

PARSERS = [PosNgramExtractor, DependencyBigramExtractor, SentenceLengthExtractor]


@Language.component("results_lang_stub_parser")
def _stub_parser(doc: Doc) -> Doc:
    for i, token in enumerate(doc):
        token.pos_ = "NOUN" if i else "PRON"
        token.lemma_ = token.text
        token.head = doc[0]
        token.dep_ = "dep" if i else "ROOT"
    return doc


def _stub(language: str) -> Language:
    nlp = spacy.blank(language)
    nlp.add_pipe("results_lang_stub_parser")
    return nlp


@pytest.fixture
def loaded(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Every (backend, model) loaded during the test; no real model is needed."""
    calls: list[tuple[str, str]] = []

    def load(model: str, exclude: object = ()) -> Language:
        calls.append(("spacy", model))
        return _stub("xx")

    def load_pipeline(lang: str, *, download_method: str) -> Language:
        assert download_method == "reuse_resources"  # loads an installed model offline
        calls.append(("spacy_stanza", lang))
        return _stub("tr")

    real_version = metadata.version
    monkeypatch.setattr(spacy, "load", load)
    monkeypatch.setitem(sys.modules, "spacy_stanza", SimpleNamespace(load_pipeline=load_pipeline))
    monkeypatch.setattr(
        metadata, "version", lambda n: "1" if n in ("spacy_stanza", "stanza") else real_version(n)
    )
    return calls


def _corpus(language: str) -> Corpus:
    return Corpus([Document("a", "eins zwei drei"), Document("b", "vier fünf")], language=language)


@pytest.mark.parametrize("cls", PARSERS)
@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("en", ("spacy", "en_core_web_trf")),
        ("de", ("spacy", "de_dep_news_trf")),
        ("es", ("spacy", "es_dep_news_trf")),
        ("fr", ("spacy", "fr_dep_news_trf")),
        ("FR", ("spacy", "fr_dep_news_trf")),
        ("tr", ("spacy_stanza", "tr")),
    ],
)
def test_model_follows_the_corpus_language(cls, language, expected, loaded, tmp_path) -> None:
    fm = cls(cache_dir=tmp_path).fit_transform(_corpus(language))
    assert loaded == [expected]
    assert fm.X.any()


@pytest.mark.parametrize("cls", PARSERS)
@pytest.mark.parametrize("language", ["en", "de", "tr", "it"])  # "it" has no registry entry
def test_explicit_spacy_model_wins(cls, language, loaded, tmp_path) -> None:
    cls(spacy_model="my_model", cache_dir=tmp_path).fit_transform(_corpus(language))
    assert loaded == [("spacy", "my_model")]


def test_naming_the_turkish_default_still_means_stanza(loaded, tmp_path) -> None:
    PosNgramExtractor(spacy_model="tr", cache_dir=tmp_path).fit(_corpus("tr"))
    assert loaded == [("spacy_stanza", "tr")]


def test_language_parameter_overrides_the_corpus(loaded, tmp_path) -> None:
    PosNgramExtractor(language="de", cache_dir=tmp_path).fit(_corpus("en"))
    assert loaded == [("spacy", "de_dep_news_trf")]


def test_fitted_language_is_kept_for_plain_lists(loaded, tmp_path) -> None:
    ex = PosNgramExtractor(cache_dir=tmp_path).fit(_corpus("de"))
    ex.transform(_corpus("de").documents)
    assert loaded == [("spacy", "de_dep_news_trf")]
    clone(ex).fit(_corpus("fr"))
    ex.fit(_corpus("es"))
    assert [m for _, m in loaded[1:]] == ["fr_dep_news_trf", "es_dep_news_trf"]


def test_cross_validation_folds_keep_the_language(loaded, tmp_path) -> None:
    FeatureTransformer(PosNgramExtractor(cache_dir=tmp_path), "de").fit(_corpus("de").documents)
    assert loaded == [("spacy", "de_dep_news_trf")]


@pytest.mark.parametrize("cls", PARSERS)
def test_language_without_a_default_model_is_refused(cls, loaded, tmp_path) -> None:
    with pytest.raises(ValueError, match=r"no default model for language 'it'.*spacy_model="):
        cls(cache_dir=tmp_path).fit_transform(_corpus("it"))
    assert loaded == []


def test_provenance_records_the_resolved_model(loaded, tmp_path) -> None:
    # Same config and tags, other model: the hashes must differ.
    corpus = _corpus("en")
    ex = PosNgramExtractor(cache_dir=tmp_path)
    first = ex.fit_transform(corpus)
    assert ex._fitted_state()["parser"] == ["spacy", "en_core_web_trf"]
    ex._pipeline.model = "other"
    assert ex._provenance(corpus) != first.provenance_hash


@pytest.mark.parametrize("cls", PARSERS)
def test_uninstalled_model_names_the_install_command(cls, tmp_path: Path) -> None:
    ex = cls(spacy_model="xx_not_a_model", cache_dir=tmp_path)
    with pytest.raises(
        OSError, match=r"'xx_not_a_model' is not installed.*python -m spacy download"
    ):
        ex.fit_transform(_corpus("de"))


@pytest.mark.parametrize("cause", [FileNotFoundError("resources.json"), OSError("no network")])
def test_missing_stanza_model_names_the_download(cause, loaded, monkeypatch, tmp_path) -> None:
    def load_pipeline(lang: str, **_: object) -> Language:
        raise cause

    monkeypatch.setitem(sys.modules, "spacy_stanza", SimpleNamespace(load_pipeline=load_pipeline))
    with pytest.raises(RuntimeError, match=r"language 'tr' not found.*stanza\.download\('tr'\)"):
        PosNgramExtractor(cache_dir=tmp_path).fit(_corpus("tr"))


def test_other_load_errors_keep_their_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(model: str, exclude: object = ()) -> Language:
        raise OSError("[E053] Could not read config file")

    monkeypatch.setattr(spacy, "load", broken)
    with pytest.raises(OSError, match=r"^\[E053\]"):
        _ = SpacyPipeline(model="m", cache_dir=tmp_path).nlp


@pytest.mark.spacy
def test_english_sentence_lengths_match_the_model_run_directly(tmp_path: Path) -> None:
    corpus = Corpus(
        [Document("a", "The cat sat on the mat. It slept."), Document("b", "Dogs run.")]
    )
    ex = SentenceLengthExtractor(spacy_model="en_core_web_sm", cache_dir=tmp_path)
    nlp = spacy.load("en_core_web_sm")
    means = [np.mean([len(s) for s in nlp(d.text).sents]) for d in corpus.documents]
    np.testing.assert_array_equal(ex.fit_transform(corpus).X[:, 0], means)


@pytest.mark.parametrize("cls", PARSERS)
def test_fitted_extractor_pickles_without_its_parser(cls, loaded, tmp_path) -> None:
    ex = cls(cache_dir=tmp_path)
    before = ex.fit_transform(_corpus("tr"))
    ex._pipeline._nlp = threading.Lock()  # Stanza's pipeline cannot be pickled either
    restored = pickle.loads(pickle.dumps(ex))
    after = restored.transform(_corpus("tr"))
    assert np.array_equal(after.X, before.X)
    assert after.provenance_hash == before.provenance_hash
