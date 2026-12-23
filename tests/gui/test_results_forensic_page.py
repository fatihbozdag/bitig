"""The Forensic page masks all texts with the word list of the language selected on it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("nicegui")
pytest.importorskip("webview")
pytest.importorskip("nicegui.testing.user_simulation")

from nicegui import ui

from bitig.corpus import Corpus, Document
from bitig.features import CharNgramExtractor
from bitig.gui.pages import forensic
from bitig.gui.state import get_state
from bitig.result import Result
from tests.gui.test_audit3_gui_pages import (
    _UNMASKING_VALUES,
    _click,
    _drive,
    _forensic_inputs,
    _fresh_state,  # noqa: F401  (autouse fixture)
    _one,
    _texts,
    _until,
)

_TURKISH = "Bu iş için çok bekledim ve ben de yoruldum. "


@pytest.mark.parametrize("mode", ["dv_ma", "dv_sa"])
@pytest.mark.parametrize("method", ["unmasking", "impostors"])
def test_distortion_masks_every_text_in_the_selected_language(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str, mode: str
) -> None:
    for folder in ("known", "pool"):
        (tmp_path / folder).mkdir()
        for name in ("a.txt", "b.txt"):
            (tmp_path / folder / name).write_text(_TURKISH * 4, encoding="utf-8")
    (tmp_path / "q_doc.txt").write_text(_TURKISH * 4, encoding="utf-8")

    texts: list[str] = []
    languages: list[str] = []

    def fake_verify(self: Any, *, questioned: str, known: Any, extractor: Any) -> Result:
        texts.extend([questioned, *(d.text for d in known.documents)])
        languages.append(known.language)
        return Result(method_name="unmasking", values=_UNMASKING_VALUES)

    fit = CharNgramExtractor.fit

    def spied_fit(self: Any, corpus: Any) -> Any:
        texts.extend(d.text for d in corpus.documents)
        languages.append(corpus.language)
        return fit(self, corpus)

    monkeypatch.setattr(forensic.Unmasking, "verify", fake_verify)
    monkeypatch.setattr(CharNgramExtractor, "fit", spied_fit)
    get_state().language = "en"  # the page's own choice counts, not the project's

    async def scenario(user: Any) -> None:
        await user.open("/forensic")
        _forensic_inputs(user, tmp_path)
        with user:
            _one(user, ui.select, "Language").value = "tr"
            _one(user, ui.select, "Method").value = method
            _one(user, ui.select, "Distortion mode").value = mode
            _one(user, ui.switch, "distortion").value = True
        _click(user, "Verify")
        await _until(lambda: "**done.**" in _texts(user) or "**failed" in _texts(user))
        assert "**done.**" in _texts(user)

    _drive(scenario)
    assert len(texts) == (3 if method == "unmasking" else 5)
    assert len(set(texts)) == 1
    assert "için çok" in texts[0] and "yoruldum" not in texts[0]
    assert languages == ["tr"]


def test_byte_order_mark_of_the_questioned_file_is_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "known").mkdir()
    (tmp_path / "known" / "a.txt").write_text(_TURKISH, encoding="utf-8")
    (tmp_path / "q_doc.txt").write_text(_TURKISH, encoding="utf-8-sig")
    texts: list[str] = []

    def fake_verify(self: Any, *, questioned: str, known: Any, extractor: Any) -> Result:
        texts.append(questioned)
        return Result(method_name="unmasking", values=_UNMASKING_VALUES)

    monkeypatch.setattr(forensic.Unmasking, "verify", fake_verify)

    async def scenario(user: Any) -> None:
        await user.open("/forensic")
        _forensic_inputs(user, tmp_path)
        _click(user, "Verify")
        await _until(lambda: "**done.**" in _texts(user) or "**failed" in _texts(user))

    _drive(scenario)
    assert texts == [_TURKISH]


def test_unmasking_refuses_short_texts_until_the_box_is_ticked(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    words = ["the", "of", "and", "to", "in", "it", "was", "his", "that", "he"]
    (tmp_path / "known").mkdir()
    (tmp_path / "known" / "a.txt").write_text(" ".join(rng.choice(words, 3000)), encoding="utf-8")
    (tmp_path / "q_doc.txt").write_text(" ".join(rng.choice(words, 2000)), encoding="utf-8")

    async def scenario(user: Any) -> None:
        await user.open("/forensic")
        _forensic_inputs(user, tmp_path)
        _click(user, "Verify")
        await _until(lambda: "**done.**" in _texts(user) or "**failed" in _texts(user))
        assert "the shorter side has 2,000 words" in _texts(user)
        with user:
            _one(user, ui.checkbox, "allow texts under 5,000 words").value = True
        _click(user, "Verify")
        await _until(lambda: "**done.**" in _texts(user))
        text = _texts(user)
        assert "**Warning:** The shorter side has 2,000 words, below the minimum" in text
        assert "This score is not a verdict" in text
        assert "**`n_chunks_used_per_side`**: `4`" in text

    _drive(scenario)


@pytest.mark.parametrize("kind", ["mfw", "char_ngram"])
def test_unmasking_uses_the_250_most_frequent_features(kind: str) -> None:
    text = " ".join(f"{a}{b}{c}" for a in "abcdefghi" for b in "abcdefghi" for c in "abcdefghi")
    corpus = Corpus(documents=[Document(id="a", text=text), Document(id="b", text=text[::-1])])
    extractor = forensic._build_unmasking_extractor(kind)
    assert extractor.scale == "zscore"
    assert extractor.fit_transform(corpus).n_features == 250


@pytest.mark.parametrize("kind", ["mfw", "char_ngram"])
def test_impostors_features_are_z_scores_of_relative_frequencies(kind: str) -> None:
    def corpus(name: str, *texts: str) -> Corpus:
        return Corpus(documents=[Document(id=f"{name}{i}", text=t) for i, t in enumerate(texts)])

    matrices = forensic._impostor_matrices(
        forensic._build_extractor(kind),
        corpus("q", "the cat sat on the mat"),
        corpus("k", "a dog ran to the park " * 50),
        corpus("i", "the bird flew over a house", "one fish swam in the sea"),
    )
    x = np.vstack([m.X for m in matrices])
    np.testing.assert_allclose(x.mean(axis=0), 0.0, atol=1e-9)
    np.testing.assert_allclose(x.std(axis=0), 1.0)
