"""Embedding extractor checks that need neither the bitig[embeddings] extra nor a model."""

from __future__ import annotations

import pytest

from bitig.corpus import Corpus, Document
from bitig.features import embeddings
from bitig.features.embeddings import (
    ContextualEmbeddingExtractor,
    SentenceEmbeddingExtractor,
)


@pytest.fixture(autouse=True)
def _pretend_extra_is_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    # Construction only checks this flag; the heavy imports happen when a model is loaded.
    monkeypatch.setattr(embeddings, "_sentence_transformers_available", True)


def test_embeddings_raises_clear_error_when_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """If sentence-transformers is absent, construction raises an informative error."""
    monkeypatch.setattr(embeddings, "_sentence_transformers_available", False)
    with pytest.raises(ImportError, match=r"bitig\[embeddings\]"):
        SentenceEmbeddingExtractor(model="custom/model-name", pool="mean")
    with pytest.raises(ImportError, match=r"bitig\[embeddings\]"):
        ContextualEmbeddingExtractor(model="custom/model-name")


def test_sentence_embedding_resolves_english_default_model() -> None:
    ex = SentenceEmbeddingExtractor()  # no model= specified
    # Resolution is lazy — happens at _fit. We inspect the stored model after construction.
    # The extractor should remember the language (default 'en') and resolve later.
    # Simulate: pretend _fit was called with an English corpus.
    c = Corpus(documents=[Document(id="d0", text="x")], language="en")
    ex._resolve_model(c)
    assert ex.model == "sentence-transformers/all-mpnet-base-v2"


def test_sentence_embedding_resolves_turkish_default_model() -> None:
    ex = SentenceEmbeddingExtractor()
    c = Corpus(documents=[Document(id="d0", text="x")], language="tr")
    ex._resolve_model(c)
    assert ex.model == "emrecan/bert-base-turkish-cased-mean-nli-stsb-tr"


def test_contextual_embedding_resolves_default_from_language() -> None:
    ex = ContextualEmbeddingExtractor()
    c = Corpus(documents=[Document(id="d0", text="x")], language="tr")
    ex._resolve_model(c)
    assert ex.model == "dbmdz/bert-base-turkish-cased"


def test_explicit_model_overrides_language_default() -> None:
    ex = SentenceEmbeddingExtractor(model="custom/model-name")
    c = Corpus(documents=[Document(id="d0", text="x")], language="tr")
    ex._resolve_model(c)
    assert ex.model == "custom/model-name"
