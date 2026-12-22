"""Bezirci-Yılmaz on the paper's own scale, and circumflex vowels in Turkish syllables."""

# ruff: noqa: RUF001, RUF002  (Turkish dotless i)

from __future__ import annotations

from math import sqrt

import pytest

from bitig.languages.readability_tr import atesman, bezirci_yilmaz, count_syllables_tr


def test_bezirci_yilmaz_reproduces_the_papers_average_text() -> None:
    # Table 6 of the paper: 2.57, 1.52, 0.59 and 0.07 words of 3, 4, 5 and 6+ syllables per
    # sentence; with 10 words per sentence Table 9 prints 9.11 (its bracket rounded to 8.3).
    words = ["araba"] * 257 + ["arabalar"] * 152 + ["arabalarda"] * 59 + ["arabalarımızda"] * 7
    words += ["ev"] * (1000 - len(words))
    assert [count_syllables_tr(w) for w in ("araba", "arabalar", "arabalarda")] == [3, 4, 5]
    assert count_syllables_tr("arabalarımızda") == 7
    text = " ".join(" ".join(words[i::100]) + "." for i in range(100))
    assert bezirci_yilmaz(text) == pytest.approx(9.11, abs=0.05)


def test_bezirci_yilmaz_counts_per_sentence() -> None:
    # Two sentences, 4 words: one 3-syllable and one 4-syllable word.
    assert bezirci_yilmaz("Bu araba. O arabalar.") == pytest.approx(
        sqrt(2 * (0.5 * 0.84 + 0.5 * 1.5))
    )


@pytest.mark.parametrize(
    ("word", "syllables"),
    [("hâlâ", 2), ("kâğıt", 2), ("rüzgâr", 2), ("millî", 2), ("sükût", 2), ("HÂLÂ", 2)],
)
def test_circumflex_vowels_are_syllables(word: str, syllables: int) -> None:
    assert count_syllables_tr(word) == syllables


def test_atesman_ignores_the_circumflex_spelling() -> None:
    old, new = "Rüzgâr hâlâ esiyor. Kâğıt uçtu.", "Rüzgar hala esiyor. Kağıt uçtu."
    assert atesman(old) == atesman(new)
