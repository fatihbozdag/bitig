"""`bitig case` / `bitig report`: markup in titles, unreadable cases, bad input files."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from bitig.cases import Case
from bitig.cli import app

runner = CliRunner()


def _case(root: Path, id: str, title: str = "t") -> Case:
    return Case.create(root, id=id, title=title, examiner="[/red] x", recipe="delta_attribution")


def test_titles_with_markup_are_printed_literally(tmp_path: Path) -> None:
    _case(tmp_path, "a", title="x [/b] [red]y")
    for command in (["list"], ["status", "a"], ["open", "a"]):
        result = runner.invoke(app, ["case", *command, "--cases-dir", str(tmp_path)])
        assert result.exit_code == 0, result.output
        assert "[/b]" in result.output


@pytest.mark.parametrize("command", ["status", "open", "run", "sign", "verify", "fork"])
def test_unreadable_case_is_an_error_message(tmp_path: Path, command: str) -> None:
    case = _case(tmp_path, "a")
    case.case_json_path.write_text("{", encoding="utf-8")
    args = ["case", command, "a", *(["b"] if command == "fork" else [])]
    result = runner.invoke(app, [*args, "--cases-dir", str(tmp_path)])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "error:" in result.output and "JSONDecodeError" in result.output


@pytest.mark.parametrize("command", ["status", "fork"])
def test_case_that_cannot_be_opened_is_an_error_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    _case(tmp_path, "a")

    def denied(case_dir: Path) -> Case:
        raise PermissionError(13, "Permission denied", str(case_dir))

    monkeypatch.setattr(Case, "load", staticmethod(denied))
    args = ["case", command, "a", *(["b"] if command == "fork" else [])]
    result = runner.invoke(app, [*args, "--cases-dir", str(tmp_path)])
    assert result.exit_code == 1
    assert "unreadable case a: PermissionError" in result.output


def test_add_evidence_checks_every_path_before_registering(tmp_path: Path) -> None:
    case = _case(tmp_path / "cases", "a")
    good = tmp_path / "good.txt"
    good.write_text("words", encoding="utf-8")
    for bad in (tmp_path / "missing.txt", tmp_path):
        result = runner.invoke(
            app,
            [
                *("case", "add-evidence", "a", str(good), str(bad)),
                *("--role", "questioned", "--cases-dir", str(tmp_path / "cases")),
            ],
        )
        assert result.exit_code == 2, result.output
    assert Case.load(case.root).record.evidence.questioned == []


def test_report_without_results_fails(tmp_path: Path) -> None:
    (tmp_path / "run").mkdir()
    out = tmp_path / "r.html"
    result = runner.invoke(app, ["report", str(tmp_path / "run"), "-o", str(out)])
    assert result.exit_code == 1
    assert "no result.json" in result.output
    assert not out.exists()
