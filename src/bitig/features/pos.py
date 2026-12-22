"""POS n-gram feature extractor — spaCy-backed tokens tagged with Universal or fine POS labels."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np

from bitig.corpus import Corpus
from bitig.features.base import BaseFeatureExtractor, _check_choice
from bitig.preprocess.pipeline import SpacyPipeline, extractor_pipeline

Tagset = Literal["coarse", "fine"]


class PosNgramExtractor(BaseFeatureExtractor):
    """POS-tag n-gram counts.

    The model and backend follow the corpus language (``bitig.languages``; Turkish is parsed
    by Stanza). ``language`` overrides the corpus language, ``spacy_model`` the model.
    """

    feature_type = "pos_ngram"

    def __init__(
        self,
        n: int = 2,
        *,
        tagset: Tagset = "coarse",
        language: str | None = None,
        spacy_model: str | None = None,
        cache_dir: str | Path = ".bitig/cache/docbin",
    ) -> None:
        self.n = n
        self.tagset = tagset
        self.language = language
        self.spacy_model = spacy_model
        # Stored as str so that sklearn `get_params()` yields a JSON-serialisable config
        # (used by the FeatureMatrix provenance hash).
        self.cache_dir = str(cache_dir)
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

    def _tag(self, token: object) -> str:
        return token.pos_ if self.tagset == "coarse" else token.tag_  # type: ignore[attr-defined, no-any-return]

    def _ngrams(self, tags: list[str]) -> list[str]:
        if self.n == 1:
            return tags
        return ["|".join(tags[i : i + self.n]) for i in range(len(tags) - self.n + 1)]

    def _fit(self, corpus: Corpus) -> None:
        _check_choice("tagset", self.tagset, get_args(Tagset))
        self._fitted_language = self.language or corpus.language
        parsed = self._pipe(corpus.language).parse(corpus)
        vocab_counter: Counter[str] = Counter()
        for spacy_doc in parsed.spacy_docs():
            tags = [self._tag(t) for t in spacy_doc if not t.is_space]
            vocab_counter.update(self._ngrams(tags))
        self._vocabulary = sorted(vocab_counter.keys())

    def _transform(self, corpus: Corpus) -> tuple[np.ndarray, list[str]]:
        index = {ng: i for i, ng in enumerate(self._vocabulary)}
        parsed = self._pipe(corpus.language).parse(corpus)
        X = np.zeros((len(corpus), len(self._vocabulary)), dtype=float)  # noqa: N806
        for row, spacy_doc in enumerate(parsed.spacy_docs()):
            tags = [self._tag(t) for t in spacy_doc if not t.is_space]
            for ng in self._ngrams(tags):
                if ng in index:
                    X[row, index[ng]] += 1
        return X, list(self._vocabulary)
