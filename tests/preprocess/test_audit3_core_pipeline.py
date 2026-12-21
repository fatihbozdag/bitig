"""Text-length refusal and cache keys of ``SpacyPipeline`` (blank model, no download)."""

from __future__ import annotations

from pathlib import Path

import pytest
import spacy

from bitig.corpus import Corpus, Document
from bitig.preprocess.pipeline import SpacyPipeline


def _pipe(tmp_path: Path) -> SpacyPipeline:
    pipe = SpacyPipeline(model="blank", cache_dir=tmp_path)
    pipe._nlp = spacy.blank("en")
    return pipe


def test_too_long_texts_are_named(tmp_path: Path) -> None:
    pipe = _pipe(tmp_path)
    pipe.nlp.max_length = 50
    corpus = Corpus([Document("short", "one two"), Document("long", "x" * 51)])
    with pytest.raises(ValueError, match=r"at most 50 characters.*long \(51 characters\)") as exc:
        pipe.parse(corpus)
    assert "short" not in str(exc.value)


def test_backend_version_is_looked_up_once_per_parse(tmp_path: Path, monkeypatch) -> None:
    pipe = _pipe(tmp_path)
    corpus = Corpus([Document(f"d{i}", f"text number {i}") for i in range(4)])
    expected = sorted(pipe._key(doc) for doc in corpus.documents)

    calls: list[str] = []
    monkeypatch.setattr("importlib.metadata.version", lambda name: calls.append(name) or "unused")
    monkeypatch.setattr(SpacyPipeline, "spacy_version", property(lambda self: spacy.__version__))
    parsed = pipe.parse(corpus)
    assert [d.text for d in parsed.spacy_docs()] == [d.text for d in corpus.documents]
    assert len(calls) == 1
    monkeypatch.undo()
    pipe.cache.clear()
    pipe.parse(corpus)
    assert pipe.cache.keys() == expected  # same keys as looking each document up on its own
