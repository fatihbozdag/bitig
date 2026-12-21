"""GUI pieces that need no rendered page."""

from __future__ import annotations

import inspect
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

pytest.importorskip("nicegui")

import bitig.gui
from bitig.cli import app
from bitig.gui.case_layout import TOKENS
from bitig.gui.helpers import md_code, required_number


def test_every_case_css_class_in_use_is_defined() -> None:
    used: set[str] = set()
    for path in (Path(bitig.gui.__file__).parent).rglob("*.py"):
        used |= set(re.findall(r'"(bitig-(?:ok|warn|err|info))"', path.read_text(encoding="utf-8")))
    assert "bitig-info" in used
    assert all(re.search(rf"\.{name} \{{", TOKENS) for name in used)


def test_dev_option_is_gone() -> None:
    from bitig.gui.launcher import launch

    assert CliRunner().invoke(app, ["gui", "--dev"]).exit_code == 2
    assert "reload" not in inspect.signature(launch).parameters


def test_file_pickers_take_keyword_arguments_only() -> None:
    pytest.importorskip("webview")
    from bitig.gui import filepicker

    for func in (filepicker.pick_folder, filepicker.pick_file, filepicker.pick_save_path):
        parameters = inspect.signature(func).parameters.values()
        assert all(p.kind is p.KEYWORD_ONLY and p.name != "title" for p in parameters)


def test_md_code_keeps_one_span() -> None:
    assert md_code("a_b `c`\n  d") == "`a_b 'c' d`"


def test_required_number() -> None:
    class Widget:
        value: float | None = 3

    assert required_number(Widget(), "n") == 3
    Widget.value = None
    with pytest.raises(ValueError, match="n is required"):
        required_number(Widget(), "n")
