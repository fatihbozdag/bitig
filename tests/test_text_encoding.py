"""Texts that look the same give the same features, however accents and the file are stored."""

# ruff: noqa: RUF001  (typographic apostrophes, Turkish dotless i)

from __future__ import annotations

import unicodedata
from pathlib import Path

import numpy as np
import pytest

from bitig import (
    CharNgramExtractor,
    FunctionWordExtractor,
    LexicalDiversityExtractor,
    MFWExtractor,
    PunctuationExtractor,
    ReadabilityExtractor,
    WordNgramExtractor,
    ZetaClassic,
)
from bitig.cases import Case
from bitig.corpus import Corpus, Document
from bitig.features.base import BaseFeatureExtractor
from bitig.features.dependency import DependencyBigramExtractor
from bitig.features.pos import PosNgramExtractor
from bitig.forensic import CategorizedCharNgramExtractor, distort_corpus, distort_text
from bitig.io import load_corpus

_TEXTS = {
    "a": "L'été, où étiez-vous? Déjà vu: l'élève était là, très gêné.",
    "b": "Bu için çok güzel İstanbul'da ağaç; örgü şöyle görünür.",
    "c": "Der Bär läuft über die Brücke. El niño también comió.",
    "d": "Où est l'élève? Le garçon était près du château.",
}


def _corpus(form: str, language: str = "fr") -> Corpus:
    return Corpus(
        [
            Document(i, unicodedata.normalize(form, t), {"author": "XY"[n % 2]})
            for n, (i, t) in enumerate(_TEXTS.items())
        ],
        language=language,
    )


_EXTRACTORS = [
    MFWExtractor(scale="none"),
    MFWExtractor(scale="zscore", lowercase=True),
    LexicalDiversityExtractor(indices=["ttr", "yules_k", "herdans_c"]),
    WordNgramExtractor(n=(1, 2)),
    WordNgramExtractor(lowercase=True, scale="zscore"),
    CharNgramExtractor(n=3),
    CharNgramExtractor(n=(2, 3), include_boundaries=True, scale="zscore"),
    CategorizedCharNgramExtractor(n=3),
    CategorizedCharNgramExtractor(n=2, lowercase=True, scale="zscore"),
    FunctionWordExtractor(),
    PunctuationExtractor(),
    ReadabilityExtractor(),
]


@pytest.mark.parametrize("extractor", _EXTRACTORS, ids=lambda e: repr(e)[:60])
def test_composed_and_decomposed_text_give_the_same_features(
    extractor: BaseFeatureExtractor,
) -> None:
    nfc = extractor.fit_transform(_corpus("NFC"))
    nfd = extractor.fit_transform(_corpus("NFD"))
    assert nfd.feature_names == nfc.feature_names
    np.testing.assert_array_equal(nfd.X, nfc.X)
    # Fitted on one form, applied to the other.
    np.testing.assert_array_equal(extractor.transform(_corpus("NFC")).X, nfc.X)


def test_mfw_tokenise_reads_decomposed_text() -> None:
    """GeneralImposters, RollingDelta and the consensus tree tokenise raw text with it."""
    decomposed = unicodedata.normalize("NFD", "été Déjà")
    assert MFWExtractor().tokenise(decomposed) == ["été", "Déjà"]
    assert MFWExtractor(lowercase=True).tokenise(decomposed) == ["été", "déjà"]


def test_zeta_is_the_same_for_decomposed_text() -> None:
    results = [
        ZetaClassic(group_by="author", min_df=1).fit_transform(_corpus(form))
        for form in ("NFC", "NFD")
    ]
    for composed, decomposed in zip(results[0].tables, results[1].tables, strict=True):
        assert decomposed.equals(composed)


def test_parser_reads_the_composed_text(tmp_path: Path) -> None:
    spacy = pytest.importorskip("spacy")
    from bitig.preprocess.pipeline import SpacyPipeline

    pipe = SpacyPipeline(language="en", model="blank", cache_dir=tmp_path)
    pipe._nlp = spacy.blank("fr")
    parsed = [[t.text for t in doc] for doc in pipe.parse(_corpus("NFC")).spacy_docs()]
    corpus = _corpus("NFD")
    again = pipe.parse(corpus)
    assert [[t.text for t in doc] for doc in again.spacy_docs()] == parsed
    assert again.corpus is corpus


def test_to_nfc_keeps_composed_documents_and_the_stored_text() -> None:
    composed, decomposed = _corpus("NFC"), _corpus("NFD")
    assert all(a is b for a, b in zip(composed, composed.to_nfc(), strict=True))
    before = decomposed.hash()
    assert decomposed.to_nfc() == composed
    assert decomposed.hash() == before != composed.hash()


@pytest.mark.parametrize("mode", ["dv_ma", "dv_sa"])
def test_distortion_is_the_same_for_decomposed_text(mode: str) -> None:
    texts = [
        [d.text for d in distort_corpus(_corpus(form, "tr"), mode=mode)]  # type: ignore[arg-type]
        for form in ("NFC", "NFD")
    ]
    assert texts[0] == texts[1]
    assert distort_text(unicodedata.normalize("NFD", "Bu için çok"), language="tr") == "Bu için çok"


# --- apostrophes in distortion ---


@pytest.mark.parametrize("mark", ["'", "’"])
def test_distortion_keeps_contractions_with_either_apostrophe(mark: str) -> None:
    text = "I don't think it's o'clock".replace("'", mark)
    assert distort_text(text) == "I don't ***** it's *******".replace("'", mark)


@pytest.mark.parametrize("mark", ["'", "’"])
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("L'homme qu'il a vu n'est pas d'ici", "L'***** qu'il a ** n'est *** d'***"),
        ("jusqu'à l'arbre", "jusqu'à l'*****"),
        ("ce qu'on dit d'aujourd'hui", "ce qu'on *** d'***********"),
        ("l' homme", "l' *****"),
    ],
)
def test_distortion_keeps_french_elided_words(mark: str, text: str, expected: str) -> None:
    out = distort_text(text.replace("'", mark), language="fr")
    assert out == expected.replace("'", mark)


def test_distortion_splits_elided_words_in_single_asterisk_mode() -> None:
    assert distort_text("l’homme d'ici", mode="dv_sa", language="fr") == "l’* d'*"


@pytest.mark.parametrize("mark", ["'", "’"])
def test_closing_quotes_are_not_masked(mark: str) -> None:
    text = "'the dogs' and 'of the'".replace("'", mark)
    assert distort_text(text) == "'the ****' and 'of the'".replace("'", mark)


def test_custom_word_list_accepts_either_apostrophe() -> None:
    assert distort_text("don't stop", function_words=["don’t"]) == "don't ****"


# --- byte-order mark ---


def test_load_corpus_drops_one_byte_order_mark(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("Hi one", encoding="utf-8-sig")
    (tmp_path / "b.txt").write_text("\ufeffHi\ufeff two", encoding="utf-8-sig")
    (tmp_path / "c.txt").write_text("Hi one", encoding="utf-8")
    texts = [d.text for d in load_corpus(tmp_path)]
    assert texts == ["Hi one", "\ufeffHi\ufeff two", "Hi one"]


@pytest.mark.spacy
def test_parser_features_ignore_the_byte_order_mark(tmp_path: Path) -> None:
    """The parser kept the mark in the first word and could tag and attach it differently."""
    texts = {"a": "The cat sat on the mat.", "b": "Dogs bark at night."}
    matrices = []
    for encoding in ("utf-8", "utf-8-sig"):
        folder = tmp_path / encoding
        folder.mkdir()
        for name, text in texts.items():
            (folder / f"{name}.txt").write_text(text, encoding=encoding)
        corpus = load_corpus(folder)
        for extractor in (PosNgramExtractor, DependencyBigramExtractor):
            ex = extractor(spacy_model="en_core_web_sm", cache_dir=tmp_path / "cache")
            matrices.append(ex.fit_transform(corpus))
    for plain, marked in zip(matrices[:2], matrices[2:], strict=True):
        assert marked.feature_names == plain.feature_names
        np.testing.assert_array_equal(marked.X, plain.X)


def test_case_corpus_drops_the_mark_and_keeps_custody(tmp_path: Path) -> None:
    marked = tmp_path / "q.txt"
    marked.write_text("\n" + unicodedata.normalize("NFD", _TEXTS["a"]), encoding="utf-8-sig")
    case = Case.create(tmp_path / "cases", id="c", title="t", examiner="x", recipe="exploration")
    entry = case.add_evidence(marked, role="questioned")
    (doc,) = case.build_corpus().documents
    assert doc.text == "\n" + unicodedata.normalize("NFD", _TEXTS["a"])
    assert entry.tokens == len(_TEXTS["a"].split())
    assert case.verify_custody() == []
    assert (case.root / entry.path).read_bytes() == marked.read_bytes()
