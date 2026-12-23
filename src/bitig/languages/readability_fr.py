"""French readability formulas.

Kandel, L., & Moles, A. (1958). Application de l'indice de Flesch à la langue française.
Cahiers d'études de radio-télévision, 19, 253-274.
Björnsson, C. H. (1968). Läsbarhet. Stockholm: Liber.

Syllables are counted as spoken vowel nuclei (``bitig.languages._syllables``); hyphenation
dictionaries undercount them.
"""

from __future__ import annotations

from bitig.languages._readability import count_sentences, split_words
from bitig.languages._syllables import count_syllables_fr


def kandel_moles(text: str) -> float:
    """Kandel-Moles (1958): 207 - 1.015 * (word/sent) - 73.6 * (syll/word)."""
    words = split_words(text)
    if not words:
        return 0.0
    n_words = len(words)
    n_syllables = sum(count_syllables_fr(w) for w in words)
    n_sentences = count_sentences(text)
    return 207.0 - 1.015 * (n_words / n_sentences) - 73.6 * (n_syllables / n_words)


def lix(text: str) -> float:
    """LIX (Björnsson 1968): (word/sent) + 100 * (long/word). long = >6 letters."""
    words = split_words(text)
    if not words:
        return 0.0
    n_words = len(words)
    n_sentences = count_sentences(text)
    n_long = sum(1 for w in words if len(w) > 6)
    return (n_words / n_sentences) + 100.0 * (n_long / n_words)
