"""scripts/regenerate_function_words.py: folding, tie order and empty input."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "regenerate_function_words.py"


def _conllu(*forms: str, upos: str = "ADP") -> str:
    return "".join(f"{i}\t{form}\t_\t{upos}\t_\t_\t_\t_\t_\t_\n" for i, form in enumerate(forms, 1))


def _run(monkeypatch: pytest.MonkeyPatch, treebank: Path, out: Path, *extra: str) -> None:
    spec = importlib.util.spec_from_file_location("regenerate_function_words", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    argv = [str(_SCRIPT), "--lang", "tr", "--treebank", str(treebank), "--out", str(out), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    module.main()


def _words(path: Path) -> list[str]:
    return [w for w in path.read_text(encoding="utf-8").splitlines() if w and w[0] != "#"]


def test_dotted_capital_i_folds_into_the_plain_word(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "a.conllu").write_text(_conllu("İçin", "için", "ile"), encoding="utf-8")
    out = tmp_path / "out.txt"
    _run(monkeypatch, tmp_path, out)
    assert _words(out) == ["için", "ile"]
    assert "Wrote 2 tokens" in capsys.readouterr().out


def test_equal_counts_are_cut_off_alphabetically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a.conllu").write_text(_conllu("ve", "ve", "ya", "da"), encoding="utf-8")
    (tmp_path / "b.conllu").write_text(_conllu("bu"), encoding="utf-8")
    out = tmp_path / "out.txt"
    _run(monkeypatch, tmp_path, out, "--n", "3")
    assert _words(out) == ["ve", "bu", "da"]


@pytest.mark.parametrize("case", ["missing", "empty", "no_closed_class"])
def test_no_usable_input_is_an_error(
    case: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    treebank = tmp_path / "tb"
    if case != "missing":
        treebank.mkdir()
    if case == "no_closed_class":
        (treebank / "a.conllu").write_text(_conllu("kedi", upos="NOUN"), encoding="utf-8")
    out = tmp_path / "out.txt"
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, treebank, out)
    assert exc.value.code == 2
    assert not out.exists()
    expected = "no closed-class tokens" if case == "no_closed_class" else "no .conllu files"
    assert expected in capsys.readouterr().err
