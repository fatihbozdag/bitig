"""The Forensic page masks all texts with the word list of the language selected on it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("nicegui")
pytest.importorskip("webview")
pytest.importorskip("nicegui.testing.user_simulation")

from nicegui import ui

from bitig.features import CharNgramExtractor
from bitig.gui.pages import forensic
from bitig.gui.state import get_state
from bitig.result import Result
from tests.gui.test_audit3_gui_pages import (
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
        return Result(method_name="unmasking", values={"accuracy_drop": 0.0})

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
