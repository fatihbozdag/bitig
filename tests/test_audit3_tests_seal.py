"""Seal verification failure branches: missing or damaged signed.json, added run files,
a different latest run, an unknown signature plugin."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bitig.case_run import perform_run
from bitig.cases import Case, SealCheck

_MINI = Path(__file__).parent / "fixtures" / "mini_corpus"


@pytest.fixture()
def signed_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Case:
    monkeypatch.delenv("BITIG_SIGNATURE_KEY", raising=False)
    case = Case.create(tmp_path / "cases", id="c", title="t", examiner="x", recipe="exploration")
    case.add_evidence(_MINI / "alice_one.txt", role="known", author="Alice")
    case.add_evidence(_MINI / "alice_two.txt", role="known", author="Alice")
    case.add_evidence(_MINI / "bob_one.txt", role="known", author="Bob")
    outcome = perform_run(case)
    assert outcome.status == "succeeded", outcome.message
    case.mark_signed()
    assert case.verify_seal().ok
    return case


def _check(case: Case, name: str) -> SealCheck:
    return next(c for c in case.verify_seal().checks if c.name == name)


def test_file_added_to_the_sealed_run_breaks_the_seal(signed_case: Case) -> None:
    run_dir = signed_case.runs_dir / str(signed_case.record.latest_run)
    (run_dir / "planted.txt").write_text("planted", encoding="utf-8")
    check = _check(signed_case, "run_outputs")
    assert not check.ok
    assert "added" in check.detail and "planted.txt" in check.detail


def test_missing_signed_json_fails(signed_case: Case) -> None:
    (signed_case.report_dir / "signed.json").unlink()
    result = signed_case.verify_seal()
    assert not result.ok
    assert [c.name for c in result.checks] == ["signed_json"]
    assert "missing" in result.checks[0].detail


def test_unreadable_signed_json_fails(signed_case: Case) -> None:
    (signed_case.report_dir / "signed.json").write_text("{", encoding="utf-8")
    result = signed_case.verify_seal()
    assert not result.ok
    assert [c.name for c in result.checks] == ["signed_json"]
    assert "cannot read" in result.checks[0].detail


def test_changed_latest_run_is_named(signed_case: Case) -> None:
    signed_case.record.latest_run = "other"
    # The state hash fails as well, so check the message and not only the overall outcome.
    check = _check(signed_case, "run_outputs")
    assert not check.ok and "latest run changed" in check.detail


def test_unknown_signature_plugin_fails(signed_case: Case) -> None:
    signed_json = signed_case.report_dir / "signed.json"
    payload = json.loads(signed_json.read_text(encoding="utf-8"))
    payload["signature_plugin_id"] = "zz"
    payload["signature"] = {"scheme": 2}
    signed_json.write_text(json.dumps(payload), encoding="utf-8")
    signed_case.record.signature_plugin_id = "zz"
    check = _check(signed_case, "signature")
    assert not check.ok and "unknown signature plugin" in check.detail
