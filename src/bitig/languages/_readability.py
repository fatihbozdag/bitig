"""Word and sentence counting shared by the readability formulas."""

from __future__ import annotations

import re
import unicodedata

_WORD_RE = re.compile(r"[^\W\d_]+", flags=re.UNICODE)
_SENTENCE_RE = re.compile(r"[.!?…]+")


def split_words(text: str) -> list[str]:
    """Runs of letters, NFC-normalised so that a decomposed accent does not split a word."""
    return _WORD_RE.findall(unicodedata.normalize("NFC", text))


def count_sentences(text: str) -> int:
    """Stretches between `[.!?…]+` that contain a word (at least 1).

    A closing quotation mark or a number left on its own is not a sentence.
    """
    return max(1, sum(1 for part in _SENTENCE_RE.split(text) if _WORD_RE.search(part)))
