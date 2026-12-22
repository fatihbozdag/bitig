"""Spanish syllable counter against a gold list of orthographic syllabifications.

The gold counts follow the academies' orthographic rules (Ortografía de la lengua española,
2010): unaccented i/u beside another vowel form one syllable with it, two of a/e/o form two,
and í/ú beside a/e/o stand alone. Known failures are listed so the accuracy stays honest.
"""

from __future__ import annotations

import pytest

from bitig.languages.readability_es import count_syllables_es, fernandez_huerta, szigriszt_pazos

ES_GOLD = {
    # no vowel sequence
    "casa": 2, "libro": 2, "sol": 1, "mesa": 2, "ventana": 3, "español": 3, "teléfono": 4,
    "mañana": 3, "árbol": 2, "universidad": 5,
    # y: a vowel alone and at the end of a word, a consonant before a vowel
    "y": 1, "rey": 1, "muy": 1, "hoy": 1, "ley": 1, "voy": 1, "hay": 1, "estoy": 2,
    "yo": 1, "ya": 1, "mayo": 2, "playa": 2, "ayer": 2, "oyó": 2, "leyes": 2, "ayuda": 3,
    # diphthongs, with and without an accent on the strong vowel
    "bueno": 2, "tiempo": 2, "puerta": 2, "agua": 2, "aire": 2, "causa": 2, "ciudad": 2,
    "viuda": 2, "cuidado": 3, "reina": 2, "deuda": 2, "camión": 2, "también": 2, "después": 2,
    "historia": 3, "gracias": 2, "fui": 1, "huir": 1, "familia": 3, "reunión": 2,
    "cuídate": 3, "veintiún": 2, "náutico": 3,
    # hiatus: two strong vowels
    "leer": 2, "poeta": 3, "teatro": 3, "caos": 2, "aéreo": 4, "real": 2, "idea": 3,
    "creer": 2, "aeropuerto": 5, "héroe": 3, "línea": 3, "ahora": 3, "alcohol": 3,
    # hiatus: accented í/ú beside a strong vowel
    "día": 2, "había": 3, "río": 2, "tenía": 3, "país": 2, "todavía": 4, "sería": 3,
    "baúl": 2, "raíz": 2, "oír": 2, "frío": 2, "maíz": 2, "policía": 4, "María": 3,
    "continúa": 4, "reúne": 3, "oído": 3, "leído": 3, "Raúl": 2, "búho": 2, "ahí": 2,
    # triphthongs, and groups longer than one syllable
    "buey": 1, "Uruguay": 3, "Paraguay": 3, "miau": 1, "estudiáis": 3, "limpiéis": 2,
    "averiguáis": 4, "vivíais": 3, "leíais": 3, "construía": 3, "paranoia": 4,
    # silent u in que, qui, gue, gui; ü is pronounced
    "que": 1, "qué": 1, "quien": 1, "aquí": 2, "queso": 2, "química": 3, "guerra": 2,
    "guitarra": 3, "sigue": 2, "siguiente": 3, "guía": 2, "seguía": 3, "guion": 1,
    "vergüenza": 3, "pingüino": 3, "lingüística": 4, "cigüeña": 3, "antiguo": 3,
    # h between vowels does not part a diphthong; doubled i does make a hiatus
    "prohibir": 2, "desahucio": 3, "chiita": 3,
}  # fmt: skip
ES_KNOWN_MISSES = {"prohibir", "desahucio", "chiita"}


def test_counter_matches_gold_except_known_misses() -> None:
    wrong = {w for w, gold in ES_GOLD.items() if count_syllables_es(w) != gold}
    assert wrong == ES_KNOWN_MISSES
    assert 1 - len(wrong) / len(ES_GOLD) >= 0.95


def test_case_does_not_matter() -> None:
    for word in ES_GOLD:
        assert count_syllables_es(word.upper()) == count_syllables_es(word), word


def test_vowelless_strings_count_zero() -> None:
    assert [count_syllables_es(w) for w in ("", "km", "Sr")] == [0, 0, 0]


def test_scores_use_the_corrected_counts() -> None:
    text = "Había un río y un país."  # 6 words, 10 syllables, 1 sentence
    assert fernandez_huerta(text) == pytest.approx(206.84 - 60 * 10 / 6 - 1.02 * 6)
    assert szigriszt_pazos(text) == pytest.approx(206.835 - 62.3 * 10 / 6 - 6)
