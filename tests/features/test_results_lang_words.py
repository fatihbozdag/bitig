"""Bundled function-word lists: contractions, and only entries that text can match."""

# ruff: noqa: RUF001  (Turkish dotless i)

from __future__ import annotations

import pytest

from bitig.corpus import Corpus, Document
from bitig.features.function_words import FunctionWordExtractor, _load_bundled_list, _tokens
from bitig.forensic.distortion import distort_text
from bitig.plumbing.textnorm import fold_lower


def _counts(text: str, language: str) -> dict[str, float]:
    corpus = Corpus([Document("d", text)], language=language)
    row = FunctionWordExtractor().fit_transform(corpus).as_dataframe().loc["d"]
    return {str(w): float(n) for w, n in row.items() if n}


def test_turkish_bir_is_counted_under_its_own_name() -> None:
    text = "Bir gün bir adam bir ev aldı ve bir at gördü."
    assert _counts(text, "tr") == {"bir": 4.0, "ve": 1.0}


def test_german_contractions_are_counted() -> None:
    counts = _counts(
        "Er ging im Wald zum Haus, am See, zur Stadt, vom Berg, beim Tor, ins Tal.", "de"
    )
    assert counts == dict.fromkeys(["er", "im", "zum", "am", "zur", "vom", "beim", "ins"], 1.0)


def test_spanish_contractions_are_counted() -> None:
    assert _counts("Al salir del puerto volvió al mar.", "es") == {"al": 2.0, "del": 1.0}


def test_french_contractions_and_negation_are_counted() -> None:
    counts = _counts("Il va au port et aux îles. Il ne part plus.", "fr")
    assert counts == {"il": 2.0, "et": 1.0, "au": 1.0, "aux": 1.0, "ne": 1.0}
    forms = ["auquel", "auxquels", "auxquelles", "duquel", "desquels", "desquelles"]
    assert _counts(" ".join(forms), "fr") == dict.fromkeys(forms, 1.0)


@pytest.mark.parametrize("apostrophe", ["'", "\u2019"])
def test_french_elided_negation_frees_the_verb(apostrophe: str) -> None:
    text = "Il n'est pas là. Je t'ai vu.".replace("'", apostrophe)
    counts = _counts(text, "fr")
    assert (counts["n'"], counts["est"], counts["t'"], counts["ai"]) == (1.0, 1.0, 1.0, 1.0)


@pytest.mark.parametrize("language", ["en", "tr", "de", "es", "fr"])
def test_every_entry_is_unique_and_reachable(language: str) -> None:
    words = _load_bundled_list(language)
    index = {w: i for i, w in enumerate(words)}
    assert len(index) == len(words)
    assert [w for w in words if fold_lower(w) != w] == []
    assert [w for w in words if _tokens(w, index) != [w]] == []


def test_list_sizes() -> None:
    # 200 generated entries each (en: 188 by hand), changed as the file headers say.
    sizes = {lang: len(_load_bundled_list(lang)) for lang in ("en", "tr", "de", "es", "fr")}
    assert sizes == {"en": 188, "tr": 151, "de": 205, "es": 202, "fr": 193}


def test_turkish_list_has_words_not_suffixes() -> None:
    # The treebank splits "güzeldi" and "öğretmenim"; its fragments are not words of a text.
    fragments = """du dı ken tı di dır ti sa dir ydi tu dum tir ydı se tur dur tır mış tü muş tım miş
        duk tim dim lı dım sanız li kü yken sak yse seniz dik dık ydü yım tik dür kiler ydu sam dü
        acaktı yız sem tum"""
    assert len(fragments.split()) == 49
    words = _load_bundled_list("tr")
    assert not set(fragments.split()) & set(words)
    assert {"mi", "mı", "mu", "mü"} <= set(words)
    assert _counts("Dik yokuşta durdu. Gördün mü?", "tr") == {"mü": 1.0}


def test_german_list_has_no_english_words() -> None:
    assert not {"the", "and"} & set(_load_bundled_list("de"))


def test_distortion_keeps_the_contractions() -> None:
    assert distort_text("Er ging im Wald", language="de") == "Er **** im ****"
    assert distort_text("Fue al mar del sur", language="es") == "Fue al *** del ***"
