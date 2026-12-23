"""Tests for FunctionWordExtractor."""

import re

import pytest

from bitig.corpus import Corpus, Document
from bitig.features.function_words import FunctionWordExtractor


def _corpus(*texts: str) -> Corpus:
    return Corpus(documents=[Document(id=f"d{i}", text=t) for i, t in enumerate(texts)])


def test_function_word_counts_the_and_of() -> None:
    ex = FunctionWordExtractor(scale="none")
    fm = ex.fit_transform(_corpus("the cat of the dog"))
    df = fm.as_dataframe()
    assert df.loc["d0", "the"] == 2
    assert df.loc["d0", "of"] == 1


def test_function_word_ignores_content_words() -> None:
    ex = FunctionWordExtractor(scale="none")
    fm = ex.fit_transform(_corpus("cat dog bird"))
    # No function words → all-zero row.
    assert fm.X.sum() == 0


def test_function_word_uses_bundled_list_by_default() -> None:
    ex = FunctionWordExtractor(scale="none")
    fm = ex.fit_transform(_corpus("a test"))
    # Bundled EN list contains "a".
    assert "a" in fm.feature_names


def test_function_word_accepts_custom_list() -> None:
    ex = FunctionWordExtractor(wordlist=["custom"], scale="none")
    fm = ex.fit_transform(_corpus("a custom word"))
    assert list(fm.feature_names) == ["custom"]


def test_function_word_uses_corpus_language_turkish() -> None:
    """Turkish corpus → Turkish function-word list loaded."""
    from bitig.corpus import Corpus, Document
    from bitig.features.function_words import FunctionWordExtractor

    c = Corpus(documents=[Document(id="d0", text="Ben ve sen gittik.")], language="tr")
    ex = FunctionWordExtractor(scale="none")
    fm = ex.fit_transform(c)
    # "ve" is among the most frequent Turkish function words — must appear.
    assert "ve" in fm.feature_names


def test_function_word_list_bundled_for_all_five_languages() -> None:
    from bitig.features.function_words import _load_bundled_list

    for lang in ["en", "tr", "de", "es", "fr"]:
        words = _load_bundled_list(lang)
        assert len(words) >= 50, f"{lang} list has only {len(words)} entries"


def test_function_word_explicit_language_overrides_corpus() -> None:
    from bitig.corpus import Corpus, Document
    from bitig.features.function_words import FunctionWordExtractor

    c = Corpus(documents=[Document(id="d0", text="the cat")], language="tr")
    ex = FunctionWordExtractor(scale="none", language="en")
    fm = ex.fit_transform(c)
    assert "the" in fm.feature_names


def test_function_word_wordlist_overrides_everything() -> None:
    from bitig.corpus import Corpus, Document
    from bitig.features.function_words import FunctionWordExtractor

    c = Corpus(documents=[Document(id="d0", text="foo bar")], language="tr")
    ex = FunctionWordExtractor(wordlist=["foo"], language="en", scale="none")
    fm = ex.fit_transform(c)
    assert list(fm.feature_names) == ["foo"]


def _en_counts(text: str) -> dict[str, float]:
    row = FunctionWordExtractor().fit_transform(_corpus(text)).as_dataframe().loc["d0"]
    return {word: n for word, n in row.items() if n}


@pytest.mark.parametrize(
    "text",
    [
        "She said 'I know what it is' and 'do not go with him'.",
        "He tried 'stopping on' one year; 'please don't' was all she said.",
        "I went to 'the place where they\nare' and 'here'.",
    ],
)
def test_function_word_before_a_closing_single_quote_is_counted(text: str) -> None:
    curly = re.sub(r"(?<!\w)'", "\u2018", text).replace("'", "\u2019")
    # The contraction keeps its apostrophe; only the quotation marks become double.
    double = re.sub(r"(?<!\w)'|'(?!\w)", '"', text)
    assert _en_counts(text) == _en_counts(double)
    assert _en_counts(curly) == _en_counts(double)


def test_clipped_dialect_words_are_not_closing_quotes() -> None:
    # an' is "and", not the article.
    assert "an" not in _en_counts("Tim an' his boys took 'em home. \"Go on,\" an' they went.")
    assert "an" not in _en_counts("I took 'em to the tailor, an' he laughed.")
    assert "a" not in _en_counts("You should 'most a' seen it.")
    assert "an" not in _en_counts("\u201cTake \u2019em,\u201d said Tim, an\u2019 left.")


def test_elided_forms_before_a_quotation_are_kept() -> None:
    c = Corpus(documents=[Document(id="d0", text="Il dit 'je pense qu'il est là'.")], language="fr")
    row = FunctionWordExtractor().fit_transform(c).as_dataframe().loc["d0"]
    assert row["qu'"] == 1
    assert row["il"] == 2


@pytest.mark.parametrize(
    "text",
    [
        "`I know what it is' he said",
        "\u201aI know what it is\u2019 he said",
        "He said '...what it is' again",
        "He said '\u2014what it is' again",
        "He said _'what it is'_ again",
    ],
)
def test_function_word_before_a_closing_single_quote_other_openings(text: str) -> None:
    assert _en_counts(text)["is"] == 1


@pytest.mark.parametrize(
    ("language", "text", "word"),
    [("de", "Er rief 'Fang an' und ging.", "an"), ("fr", "Il dit 'il y en a' ici.", "a")],
)
def test_an_and_a_before_a_closing_quote_count_outside_english(
    language: str, text: str, word: str
) -> None:
    c = Corpus(documents=[Document(id="d0", text=text)], language=language)
    row = FunctionWordExtractor().fit_transform(c).as_dataframe().loc["d0"]
    assert row[word] == 1
