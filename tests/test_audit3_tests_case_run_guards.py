"""Input guards of Case verification runs, and a run that raises."""

from __future__ import annotations

from pathlib import Path

import pytest

from bitig.case_run import perform_run
from bitig.cases import Case

_MINI = Path(__file__).parent / "fixtures" / "mini_corpus"


@pytest.mark.parametrize(
    ("problem", "keyword"),
    [
        ("no_questioned", "questioned document"),
        ("group_by", "by author"),
        ("unlabelled_known", "author label"),
        ("one_author", "impostors"),
    ],
)
def test_unusable_verification_input_blocks_the_run(
    tmp_path: Path, problem: str, keyword: str
) -> None:
    case = Case.create(tmp_path / "cases", id="c", title="t", examiner="x", recipe="imposters_lr")
    if problem != "no_questioned":
        case.add_evidence(_MINI / "alice_two.txt", role="questioned")
    case.add_evidence(_MINI / "alice_one.txt", role="known", author="Alice")
    if problem != "one_author":
        case.add_evidence(_MINI / "bob_one.txt", role="known", author="Bob")
    if problem == "unlabelled_known":
        case.add_evidence(_MINI / "bob_two.txt", role="known", author=None)
    case.set_param("methods[verify].candidate", "Alice")
    if problem == "group_by":
        case.set_param("methods[verify].group_by", "genre")

    outcome = perform_run(case)
    assert outcome.status == "blocked", outcome.message
    assert keyword in outcome.message
    assert case.record.latest_run is None


def test_run_that_raises_is_failed_and_not_registered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = Case.create(tmp_path / "cases", id="c", title="t", examiner="x", recipe="exploration")
    case.add_evidence(_MINI / "alice_one.txt", role="known", author="Alice")
    case.add_evidence(_MINI / "bob_one.txt", role="known", author="Bob")

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise ValueError("no run today")

    monkeypatch.setattr("bitig.case_run.run_study", _boom)
    outcome = perform_run(case)
    assert outcome.status == "failed"
    assert "no run today" in outcome.message
    assert case.record.latest_run is None
