"""Tests for PunctuationExtractor."""

import re
from pathlib import Path

import pytest

from bitig.corpus import Corpus, Document
from bitig.features.punctuation import PunctuationExtractor

_DOCS = Path(__file__).parents[2] / "docs" / "site" / "concepts"


def _corpus(*texts: str) -> Corpus:
    return Corpus(documents=[Document(id=f"d{i}", text=t) for i, t in enumerate(texts)])


def test_punctuation_counts_periods_and_commas() -> None:
    ex = PunctuationExtractor()
    fm = ex.fit_transform(_corpus("Hello, world. Hello, again."))
    df = fm.as_dataframe()
    assert df.loc["d0", ","] == 2
    assert df.loc["d0", "."] == 2


def test_punctuation_ignores_word_characters() -> None:
    ex = PunctuationExtractor()
    fm = ex.fit_transform(_corpus("nowordschars"))
    assert fm.X.sum() == 0


def test_punctuation_includes_question_exclamation() -> None:
    ex = PunctuationExtractor()
    fm = ex.fit_transform(_corpus("What? Really!"))
    df = fm.as_dataframe()
    assert df.loc["d0", "?"] == 1
    assert df.loc["d0", "!"] == 1


@pytest.mark.parametrize("page", ["features.md", "features.tr.md"])
def test_docs_conversion_snippet_makes_typeset_text_count_as_ascii(page: str) -> None:
    text = (_DOCS / page).read_text(encoding="utf-8")
    snippet = next(s for s in re.findall(r"```python\n(.*?)```", text, re.S) if "marks = {" in s)
    typeset = "“It’s so”—„he“ «said» ‹so› ‚so‘ ‘so’ 1–2…"  # noqa: RUF001
    plain = "\"It's so\"--\"he\" \"said\" 'so' 'so' 'so' 1-2..."
    namespace = {"corpus": _corpus(typeset)}
    exec(snippet, namespace)
    assert namespace["corpus"].documents[0].text == plain
    fm = PunctuationExtractor().fit_transform(_corpus(typeset, plain))
    assert fm.X[0].sum() == 0
    assert fm.X[1].sum() == sum(not c.isalnum() and c != " " for c in plain)
