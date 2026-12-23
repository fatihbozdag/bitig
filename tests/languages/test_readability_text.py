"""Word and sentence counting shared by the German, Spanish, French and Turkish formulas."""

from __future__ import annotations

import unicodedata

import pytest

from bitig.corpus import Corpus, Document
from bitig.features.readability import _INDEX_REGISTRY, ReadabilityExtractor
from bitig.languages.readability_es import count_syllables_es
from bitig.languages.readability_tr import count_syllables_tr

TEXTS = {
    "de": 'Er sagte: "Geh über die Straße!"',
    "es": 'Él dijo: "¡Vete al jardín mañana!"',
    "fr": "Il a dit : «\u00a0Va à l'école\u00a0!\u00a0»",
    "tr": 'Bana dedi ki: "Şimdi eve dön, çocuğum!"',
    "en": "The naïve café owner gave his résumé to a señor near the façade. He was blasé today.",
}
FORMULAS = [
    pytest.param(lang, name, id=f"{lang}-{name}")
    for lang, indices in _INDEX_REGISTRY.items()
    if lang != "en"
    for name in indices
]


@pytest.mark.parametrize(("lang", "name"), FORMULAS)
@pytest.mark.parametrize("fragment", ['"', " »", " (1) ", "\n—", ' — … "'])
def test_a_fragment_without_a_word_is_not_a_sentence(lang: str, name: str, fragment: str) -> None:
    formula = _INDEX_REGISTRY[lang][name]
    plain = TEXTS[lang].rstrip('"» \u00a0')
    assert formula(plain + fragment) == formula(plain)


@pytest.mark.parametrize(("lang", "name"), FORMULAS)
def test_formulas_are_the_same_for_decomposed_text(lang: str, name: str) -> None:
    formula = _INDEX_REGISTRY[lang][name]
    assert formula(unicodedata.normalize("NFD", TEXTS[lang])) == formula(TEXTS[lang])


@pytest.mark.parametrize("lang", sorted(TEXTS))
def test_extractor_gives_the_same_row_for_decomposed_text(lang: str) -> None:
    corpus = Corpus(
        documents=[
            Document(id=form, text=unicodedata.normalize(form, TEXTS[lang]))
            for form in ("NFC", "NFD")
        ],
        language=lang,
    )
    X = ReadabilityExtractor(indices=list(_INDEX_REGISTRY[lang])).fit_transform(corpus).X
    assert X[0].tolist() == X[1].tolist()


def test_spanish_and_turkish_syllables_are_the_same_for_decomposed_words() -> None:
    for count, words in (
        (count_syllables_es, ("día", "país", "pingüino", "continúa", "mañana")),
        (count_syllables_tr, ("hâlâ", "çocuğum", "İstanbul", "gözlükçü")),
    ):
        for word in words:
            assert count(unicodedata.normalize("NFD", word)) == count(word), word
