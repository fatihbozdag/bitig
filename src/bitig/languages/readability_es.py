"""Spanish readability formulas.

Fernández-Huerta, J. (1959). Medidas sencillas de lecturabilidad. Consigna, 214, 29-32.
Szigriszt-Pazos, F. (1992). Sistemas predictivos de legibilidad del mensaje escrito: fórmula de
perspicuidad. PhD thesis, Universidad Complutense de Madrid. (a.k.a. INFLESZ)

Syllables are counted per vowel group by the orthographic rules: a, e and o are each a syllable,
unaccented i and u join their neighbours, and í or ú next to a, e or o is a syllable of its own.
``tests/languages/test_results_lang_syllables_es.py`` records the accuracy on a gold list.
"""

from __future__ import annotations

import re

_SPANISH_VOWELS = "aeiouáéíóúü"
_WORD_RE = re.compile(r"[^\W\d_]+", flags=re.UNICODE)
_SENTENCE_RE = re.compile(r"[.!?…]+")
_VOWEL_GROUP_RE = re.compile(f"[{_SPANISH_VOWELS}]+")
_SILENT_U_RE = re.compile(r"(?<=[qg])u(?=[eiéí])")
_VOCALIC_Y_RE = re.compile(f"y(?![{_SPANISH_VOWELS}])")
# The vowels that head a syllable within a group: strong ones, and í/ú beside a strong one.
_NUCLEUS_RE = re.compile(r"[aeoáéó]|[íú](?=[aeoáéó])|(?<=[aeoáéó])[íú]")


def count_syllables_es(word: str) -> int:
    """Count Spanish syllables: diphthongs count once, hiatuses twice.

    The *u* of *que, qui, gue, gui* is silent (*ü* is not), and *y* is a vowel unless one
    follows it (*y*, *rey*, but *mayo*). Known limits: *h* always separates vowels, so
    *prohibir* counts three, and doubled *ii* counts once.
    """
    w = _VOCALIC_Y_RE.sub("i", _SILENT_U_RE.sub("", word.lower()))
    # A group without a strong vowel (sin, viuda, lingüística) is a single syllable.
    return sum(max(1, len(_NUCLEUS_RE.findall(group))) for group in _VOWEL_GROUP_RE.findall(w))


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def _sentence_count(text: str) -> int:
    parts = [p for p in _SENTENCE_RE.split(text) if p.strip()]
    return max(1, len(parts))


def fernandez_huerta(text: str) -> float:
    """Fernández-Huerta (1959): 206.84 - 60*(syll/word) - 1.02*(word/sent)."""
    words = _words(text)
    if not words:
        return 0.0
    n_words = len(words)
    n_syllables = sum(count_syllables_es(w) for w in words)
    n_sentences = _sentence_count(text)
    return 206.84 - 60.0 * (n_syllables / n_words) - 1.02 * (n_words / n_sentences)


def szigriszt_pazos(text: str) -> float:
    """Szigriszt-Pazos (1992), a.k.a. INFLESZ: 206.835 - 62.3*(syll/word) - (word/sent)."""
    words = _words(text)
    if not words:
        return 0.0
    n_words = len(words)
    n_syllables = sum(count_syllables_es(w) for w in words)
    n_sentences = _sentence_count(text)
    return 206.835 - 62.3 * (n_syllables / n_words) - (n_words / n_sentences)
