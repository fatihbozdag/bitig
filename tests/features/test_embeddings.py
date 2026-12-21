"""Tests for embedding-based feature extractors — requires bitig[embeddings].

The checks that need neither the extra nor a model are in test_audit3_tests_embeddings.py.
"""

from __future__ import annotations

import pytest

from bitig.corpus import Corpus, Document

# bitig.features.embeddings imports without the extra (the heavy deps load lazily), so
# guard on the optional dependency itself (audit 2026-09-26: the old guard never skipped).
pytest.importorskip("sentence_transformers", reason="requires bitig[embeddings]")

pytestmark = pytest.mark.slow  # Model loading is slow.

_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _corpus(*texts: str) -> Corpus:
    return Corpus(documents=[Document(id=f"d{i}", text=t) for i, t in enumerate(texts)])


def test_sentence_embedding_extractor_produces_fixed_dim() -> None:
    from bitig.features.embeddings import SentenceEmbeddingExtractor

    ex = SentenceEmbeddingExtractor(model=_MODEL, pool="mean")
    fm = ex.fit_transform(_corpus("Hello world.", "The quick brown fox jumped."))
    # all-MiniLM-L6-v2 is 384-dim.
    assert fm.X.shape == (2, 384)
    assert fm.feature_names[:3] == ["emb_0", "emb_1", "emb_2"]


def test_sentence_embedding_similar_texts_have_high_cosine_sim() -> None:
    from bitig.features.embeddings import SentenceEmbeddingExtractor

    ex = SentenceEmbeddingExtractor(model=_MODEL, pool="mean")
    fm = ex.fit_transform(
        _corpus(
            "The cat sat on the mat.",
            "A cat was sitting on the mat.",
            "Quantum chromodynamics governs strong interactions.",
        )
    )
    from sklearn.metrics.pairwise import cosine_similarity

    sims = cosine_similarity(fm.X)
    # First two are near-paraphrases; third is unrelated physics.
    assert sims[0, 1] > sims[0, 2]
    assert sims[0, 1] > sims[1, 2]


def test_sentence_embedding_handles_empty_text() -> None:
    from bitig.features.embeddings import SentenceEmbeddingExtractor

    ex = SentenceEmbeddingExtractor(model=_MODEL, pool="mean")
    fm = ex.fit_transform(_corpus("", "hello"))
    assert fm.X.shape == (2, 384)
