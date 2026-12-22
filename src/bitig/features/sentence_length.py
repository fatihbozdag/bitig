"""Sentence-length distribution features: mean, standard deviation, skew.

Length is counted in spaCy tokens, so punctuation marks count (whitespace tokens do not):
"The cat sleeps." has length 4.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import skew

from bitig.corpus import Corpus
from bitig.features.base import BaseFeatureExtractor
from bitig.preprocess.pipeline import SpacyPipeline, extractor_pipeline


class SentenceLengthExtractor(BaseFeatureExtractor):
    """Mean, SD and skew of sentence length in spaCy tokens.

    The model and backend follow the corpus language (``bitig.languages``; Turkish is parsed
    by Stanza). ``language`` overrides the corpus language, ``spacy_model`` the model.
    """

    feature_type = "sentence_length"

    def __init__(
        self,
        *,
        language: str | None = None,
        spacy_model: str | None = None,
        cache_dir: str | Path = ".bitig/cache/docbin",
    ) -> None:
        self.language = language
        self.spacy_model = spacy_model
        # Stored as str so that sklearn `get_params()` yields a JSON-serialisable config
        # (used by the FeatureMatrix provenance hash).
        self.cache_dir = str(cache_dir)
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

    def _fit(self, corpus: Corpus) -> None:
        self._fitted_language = self.language or corpus.language

    def _transform(self, corpus: Corpus) -> tuple[np.ndarray, list[str]]:
        parsed = self._pipe(corpus.language).parse(corpus)
        X = np.zeros((len(corpus), 3), dtype=float)  # noqa: N806
        for row, spacy_doc in enumerate(parsed.spacy_docs()):
            lengths = [sum(1 for t in sent if not t.is_space) for sent in spacy_doc.sents]
            if not lengths:
                continue
            X[row, 0] = float(np.mean(lengths))
            X[row, 1] = float(np.std(lengths, ddof=0))
            # scipy.stats.skew warns on catastrophic cancellation when values are identical;
            # guard with a variance check to keep the output well-defined (skew is 0 for constant data).
            X[row, 2] = float(skew(lengths)) if len(lengths) > 2 and np.var(lengths) > 0 else 0.0
        return X, ["mean", "sd", "skew"]
