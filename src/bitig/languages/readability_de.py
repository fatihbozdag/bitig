"""German readability formulas.

Amstad, T. (1978). Wie verständlich sind unsere Zeitungen? Zurich: Studenten-Schreib-Service.
Bamberger, R., & Vanecek, E. (1984). Lesen — Verstehen — Lernen — Schreiben: Die
Schwierigkeitsstufen von Texten in deutscher Sprache. Wien: Jugend und Volk.

Syllables are counted as vowel nuclei (``bitig.languages._syllables``); hyphenation
dictionaries undercount them.
"""

from __future__ import annotations

from bitig.languages._readability import count_sentences, split_words
from bitig.languages._syllables import count_syllables_de


def flesch_amstad(text: str) -> float:
    """Flesch-Amstad (1978): 180 - ASL - 58.5 * ASW.

    ASL = avg sentence length (words); ASW = avg syllables per word. Higher = easier.
    """
    words = split_words(text)
    if not words:
        return 0.0
    n_words = len(words)
    n_sentences = count_sentences(text)
    n_syllables = sum(count_syllables_de(w) for w in words)
    asl = n_words / n_sentences
    asw = n_syllables / n_words
    return 180.0 - asl - 58.5 * asw


def wiener_sachtextformel(text: str) -> float:
    """Wiener Sachtextformel I (Bamberger & Vanecek 1984).

    Formula: 0.1935 * MS + 0.1672 * SL + 0.1297 * IW - 0.0327 * ES - 0.875
      MS = percent of words with ≥3 syllables
      SL = average sentence length
      IW = percent of words with >6 letters
      ES = percent of monosyllabic words

    Result is a school-grade (roughly 4-15); higher = harder.
    """
    words = split_words(text)
    if not words:
        return 0.0
    n_words = len(words)
    n_sentences = count_sentences(text)
    sl = n_words / n_sentences

    n_ms = sum(1 for w in words if count_syllables_de(w) >= 3)
    n_iw = sum(1 for w in words if len(w) > 6)
    n_es = sum(1 for w in words if count_syllables_de(w) == 1)

    ms_pct = 100.0 * n_ms / n_words
    iw_pct = 100.0 * n_iw / n_words
    es_pct = 100.0 * n_es / n_words

    return 0.1935 * ms_pct + 0.1672 * sl + 0.1297 * iw_pct - 0.0327 * es_pct - 0.875
