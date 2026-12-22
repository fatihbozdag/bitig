"""Unmasking builds language-dependent features in the language of its corpora."""

from __future__ import annotations

import numpy as np
import pytest

from bitig.corpus import Corpus, Document
from bitig.features import FunctionWordExtractor
from bitig.forensic import Unmasking

pytestmark = pytest.mark.filterwarnings("ignore:unmasking:UserWarning")

_WORDS = {
    "fr": ["le", "la", "et", "dans", "avec", "pour", "maison", "jardin", "arbre", "route"],
    "en": ["the", "and", "with", "from", "into", "under", "house", "garden", "tree", "road"],
}


def _text(language: str, seed: int) -> str:
    return " ".join(np.random.default_rng(seed).choice(_WORDS[language], 200))


def _corpus(language: str, seed: int) -> Corpus:
    return Corpus(documents=[Document(id="d", text=_text(language, seed))], language=language)


def _word_list(questioned: Corpus | Document | str, known: Corpus | Document | str) -> set[str]:
    result = Unmasking(
        chunk_size=40, n_rounds=2, n_eliminate=1, n_folds=2, allow_short=True
    ).verify(questioned=questioned, known=known, extractor=FunctionWordExtractor())
    return {word for counts in result.values["elimination_counts"] for word in counts}


@pytest.mark.parametrize("as_corpus", ["both", "known", "questioned"])
def test_corpus_language_selects_the_function_words(as_corpus: str) -> None:
    questioned = _corpus("fr", 0) if as_corpus != "known" else _text("fr", 0)
    known = _corpus("fr", 1) if as_corpus != "questioned" else _text("fr", 1)
    words = _word_list(questioned, known)
    assert {"le", "dans", "avec"} <= words
    assert "the" not in words


def test_text_and_document_inputs_stay_english() -> None:
    assert "the" in _word_list(_text("en", 0), Document(id="k", text=_text("en", 1)))


def test_corpora_of_different_languages_are_refused() -> None:
    with pytest.raises(ValueError, match=r"different languages \['en', 'fr'\]"):
        _word_list(_corpus("fr", 0), _corpus("en", 1))
