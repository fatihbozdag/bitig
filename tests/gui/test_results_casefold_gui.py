"""The GUI writes and shows whether word counts ignore case, and leaves older cases alone."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

pytest.importorskip("nicegui")
pytest.importorskip("webview")
pytest.importorskip("nicegui.testing.user_simulation")

from nicegui import ui

from bitig.cases import Case
from bitig.features import CharNgramExtractor
from bitig.gui.pages import forensic
from tests.gui.test_audit3_gui_pages import (
    _case,
    _click,
    _corpus,
    _drive,
    _fresh_state,  # noqa: F401  (autouse fixture)
    _load_state,
    _one,
    _open_tile,
    _saved_study,
)


def _older_case(tmp_path: Path, recipe: str) -> Case:
    """A case that does not hold the setting, as made by bitig 0.3.2 and earlier."""
    case = _case(tmp_path, recipe)
    case.record.overrides = {}
    case.regenerate_study_yaml()
    case.save()
    return case


def _study(case: Case) -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load(case.study_yaml_path.read_text("utf-8"))
    return loaded


@pytest.mark.parametrize(
    ("kind", "params"),
    [
        ("mfw", {"n": 200, "lowercase": True}),
        ("word_ngram", {"n": 3, "lowercase": True}),
        ("char_ngram", {"n": 3}),
        ("function_word", {}),
    ],
)
def test_study_page_writes_lowercase(tmp_path: Path, kind: str, params: dict[str, Any]) -> None:
    _load_state(_corpus(tmp_path, "one"))

    async def scenario(user: Any) -> None:
        await user.open("/study")
        with user:
            _one(user, ui.select, "Feature").value = kind
        saved = _saved_study(user, tmp_path / "study.yaml")
        assert saved["features"][0]["params"] == params
        if "lowercase" not in params:
            with pytest.raises(AssertionError):
                _one(user, ui.switch, "Ignore case")
            return
        with user:
            _one(user, ui.switch, "Ignore case").value = False
        saved = _saved_study(user, tmp_path / "study.yaml")
        assert saved["features"][0]["params"] == params | {"lowercase": False}

    _drive(scenario)


def test_forensic_page_counts_words_ignoring_case() -> None:
    extractor = forensic._build_extractor("mfw")
    assert (extractor.n, extractor.lowercase) == (500, True)
    assert isinstance(forensic._build_extractor("char_ngram"), CharNgramExtractor)


@pytest.mark.parametrize(
    ("recipe", "shown"),
    [("delta_attribution", False), ("exploration", False), ("imposters_lr", True)],
)
def test_drawer_shows_the_value_in_force_and_keeps_an_older_case(
    tmp_path: Path, recipe: str, shown: bool
) -> None:
    case = _older_case(tmp_path, recipe)

    async def scenario(user: Any) -> None:
        await user.open("/case/c1/method")
        _open_tile(user, recipe)
        assert _one(user, ui.switch, "Ignore case").value is shown
        if recipe == "imposters_lr":
            with user:
                _one(user, ui.input, "andidate").value = "Alice"
        _click(user, "Save")
        assert "lowercase" not in case.study_yaml_path.read_text("utf-8")
        assert _study(case)["seed"] == 42  # the save did happen

        await user.open("/case/c1/method")
        _open_tile(user, recipe)
        with user:
            _one(user, ui.switch, "Ignore case").value = not shown
        _click(user, "Save")
        study = _study(case)
        entry = study["methods" if recipe == "imposters_lr" else "features"][0]
        assert entry["lowercase"] is (not shown)

    _drive(scenario)


def test_drawer_switching_an_older_case_uses_the_new_setting(tmp_path: Path) -> None:
    case = _older_case(tmp_path, "exploration")

    async def scenario(user: Any) -> None:
        await user.open("/case/c1/method")
        _open_tile(user, "delta_attribution")
        assert _one(user, ui.switch, "Ignore case").value is True
        _click(user, "Save")
        assert _study(case)["features"][0]["lowercase"] is True

    _drive(scenario)
