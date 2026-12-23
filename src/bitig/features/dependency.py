"""Dependency bigram feature extractor — (head_lemma, dep_label, child_lemma) triples."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from bitig.corpus import Corpus
from bitig.features.base import BaseFeatureExtractor
from bitig.plumbing.textnorm import fold_lower
from bitig.preprocess.pipeline import SpacyPipeline, extractor_pipeline


class DependencyBigramExtractor(BaseFeatureExtractor):
    """Counts of (head lemma, relation, child lemma) triples.

    A sentence root has no head and yields no triple. The model and backend follow the corpus
    language (``bitig.languages``; Turkish is parsed by Stanza). ``language`` overrides the
    corpus language, ``spacy_model`` the model.
    """

    feature_type = "dependency_bigram"

    def __init__(
        self,
        *,
        language: str | None = None,
        spacy_model: str | None = None,
        cache_dir: str | Path = ".bitig/cache/docbin",
        lowercase: bool = True,
    ) -> None:
        self.language = language
        self.spacy_model = spacy_model
        # Stored as str so that sklearn `get_params()` yields a JSON-serialisable config
        # (used by the FeatureMatrix provenance hash).
        self.cache_dir = str(cache_dir)
        self.lowercase = lowercase
        self._vocabulary: list[str] = []
        self._fitted_language: str | None = None
        self._pipeline: SpacyPipeline | None = None

    def _pipe(self, corpus_language: str = "en") -> SpacyPipeline:
        # Once fitted, the training language stays: the vocabulary belongs to that model's
        # tags, and sklearn's splitters pass plain lists, which carry no language.
        self._pipeline = extractor_pipeline(
            self._pipeline,
            language=self.language or self._fitted_language or corpus_language,
            spacy_model=self.spacy_model,
            cache_dir=self.cache_dir,
        )
        return self._pipeline

    def _fitted_state(self) -> dict[str, Any]:
        # The model is resolved when parsing, so get_params() alone would not record it.
        pipe = self._pipeline
        parser = None if pipe is None else [pipe.backend, pipe.model]
        return {**super()._fitted_state(), "parser": parser}

    def _triples(self, spacy_doc: object) -> list[str]:
        out = []
        for tok in spacy_doc:  # type: ignore[attr-defined]
            if tok.is_space or tok.head.i == tok.i:  # skip whitespace and root self-loops
                continue
            head_lemma = fold_lower(tok.head.lemma_) if self.lowercase else tok.head.lemma_
            child_lemma = fold_lower(tok.lemma_) if self.lowercase else tok.lemma_
            out.append(f"{head_lemma}|{tok.dep_}|{child_lemma}")
        return out

    def _fit(self, corpus: Corpus) -> None:
        self._fitted_language = self.language or corpus.language
        parsed = self._pipe(corpus.language).parse(corpus)
        counter: Counter[str] = Counter()
        for spacy_doc in parsed.spacy_docs():
            counter.update(self._triples(spacy_doc))
        self._vocabulary = sorted(counter.keys())

    def _transform(self, corpus: Corpus) -> tuple[np.ndarray, list[str]]:
        index = {t: i for i, t in enumerate(self._vocabulary)}
        parsed = self._pipe(corpus.language).parse(corpus)
        X = np.zeros((len(corpus), len(self._vocabulary)), dtype=float)  # noqa: N806
        for row, spacy_doc in enumerate(parsed.spacy_docs()):
            for triple in self._triples(spacy_doc):
                if triple in index:
                    X[row, index[triple]] += 1
        return X, list(self._vocabulary)
