"""Case integrity: stale handles, seals, forks, failed operations, malformed input."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import bitig.case_run as case_run
from bitig.case_run import perform_run
from bitig.cases import Case, CaseError, fork_case, scan_cases
from bitig.recipes import RECIPES, new_case_overrides, resolve_recipe
from bitig.report.case_report import build_case_report
from bitig.signatures import HmacSignaturePlugin, verify_hmac_signature
from tests._signable import make_signable

_KEY = "test-key"


def _case(tmp_path: Path, recipe: str = "delta_attribution", id: str = "c") -> Case:
    return Case.create(tmp_path / "cases", id=id, title="t", examiner="x", recipe=recipe)


def _text(tmp_path: Path, name: str, content: str = "some words here") -> Path:
    path = tmp_path / "src" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _verification_case(tmp_path: Path) -> Case:
    case = _case(tmp_path, "imposters_lr")
    case.add_evidence(_text(tmp_path, "q.txt"), role="questioned")
    case.add_evidence(_text(tmp_path, "a.txt"), role="known", author="Alice")
    case.add_evidence(_text(tmp_path, "b.txt"), role="known", author="Bob")
    case.set_param("methods[verify].candidate", "Alice")
    return case


def _sign(case: Case) -> None:
    make_signable(case).mark_signed(signature_plugin=HmacSignaturePlugin(_KEY))


# --- stale handles ----------------------------------------------------------


@pytest.mark.parametrize(
    "mutate",
    [
        lambda h, src: h.set_param("seed", 7),
        lambda h, src: h.change_recipe("exploration"),
        lambda h, src: h.add_evidence(src, role="questioned"),
        lambda h, src: h.regenerate_study_yaml(),
    ],
)
def test_stale_handle_cannot_break_the_seal(
    tmp_path: Path, mutate: Callable[[Case, Path], Any]
) -> None:
    case = make_signable(_case(tmp_path))
    stale = Case.load(case.root)
    _sign(case)
    with pytest.raises(CaseError, match="another handle"):
        mutate(stale, _text(tmp_path, "late.txt"))
    assert Case.load(case.root).verify_seal(signature_key=_KEY).status == "verified"


def test_failed_save_leaves_no_evidence_copy_or_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case(tmp_path)

    def fail(self: Case) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(Case, "save", fail)
        with pytest.raises(OSError, match="disk full"):
            case.add_evidence(_text(tmp_path, "a.txt"), role="questioned")
    assert case.record.evidence.all_files() == []
    assert case.unregistered_evidence_files() == []


# --- forks ------------------------------------------------------------------


def test_custody_history_survives_a_fork_of_a_fork(tmp_path: Path) -> None:
    f0 = _case(tmp_path, "imposters_lr", id="f0")
    entry = f0.add_evidence(_text(tmp_path, "a.txt"), role="known", author="A")
    (f0.root / entry.path).write_text("first change", encoding="utf-8")
    f0.reacknowledge_evidence(entry.path, reason="OCR fix")
    (f0.root / entry.path).write_text("second change", encoding="utf-8")
    f1 = fork_case(f0.root, "f1", acknowledge_mismatch="client re-export")
    f2 = fork_case(f1.root, "f2")
    html = build_case_report(f2).read_text(encoding="utf-8")
    for text in ("MISMATCH", "client re-export", "OCR fix", "f0", "f1"):
        assert text in html
    assert f2.record.custody_log == []  # f2's own evidence was never re-acknowledged


def test_fork_of_a_plain_case_records_no_history_keys(tmp_path: Path) -> None:
    case = _case(tmp_path)
    case.add_evidence(_text(tmp_path, "a.txt"), role="known", author="A")
    forked_from = fork_case(case.root, "f").record.forked_from
    assert forked_from is not None
    assert set(forked_from) == {
        "case_id",
        "at",
        "case_state_hash",
        "evidence",
        "custody_mismatches",
    }


def test_failed_fork_can_be_retried(tmp_path: Path) -> None:
    """A case from before unique stems were enforced cannot be forked as it is."""
    case = _case(tmp_path, id="old")
    case.add_evidence(_text(tmp_path, "a.txt"), role="known", author="A")
    second = _text(tmp_path, "a.md")
    entry = case.add_evidence(second, role="known", author="A", dest_name="b.md")
    os.rename(case.root / entry.path, case.root / "evidence/known/a.md")
    entry.path = "evidence/known/a.md"
    case.save()
    for _ in range(2):
        with pytest.raises(CaseError, match="already registered"):
            fork_case(case.root, "f")
        assert not (tmp_path / "cases" / "f").exists()


def test_failed_create_can_be_retried(tmp_path: Path) -> None:
    bad = {"methods": [{"id": "m", "kind": "no_such_kind"}]}
    for _ in range(2):
        with pytest.raises(ValidationError):
            Case.create(
                tmp_path / "cases", id="c", title="t", examiner="x", recipe="custom", overrides=bad
            )
        assert not (tmp_path / "cases" / "c").exists()
    _case(tmp_path)
    with pytest.raises(CaseError, match="already exists"):
        _case(tmp_path)


# --- signing preconditions --------------------------------------------------


def _result_json(case: Case) -> Path:
    return next((case.runs_dir / str(case.record.latest_run)).glob("*/result.json"))


def test_edited_run_output_blocks_signing(tmp_path: Path) -> None:
    case = make_signable(_case(tmp_path))
    assert case.sign_blockers() == []
    path = _result_json(case)
    path.write_text(path.read_text().replace('"x": 1', '"x": 2'), encoding="utf-8")
    assert any("changed after the run was recorded" in b for b in case.sign_blockers())
    with pytest.raises(CaseError, match="changed after the run was recorded"):
        case.mark_signed()


@pytest.mark.parametrize("damage", ["delete", "truncate"])
def test_run_without_readable_result_blocks_signing(tmp_path: Path, damage: str) -> None:
    case = make_signable(_case(tmp_path))
    case.record.latest_run_manifest_hash = None  # as registered by an older version
    if damage == "delete":
        _result_json(case).unlink()
    else:
        _result_json(case).write_text("{", encoding="utf-8")
    assert any("result.json" in b for b in case.sign_blockers())


def test_case_without_manifest_hash_is_unchanged(tmp_path: Path) -> None:
    case = make_signable(_case(tmp_path))
    data = json.loads(case.case_json_path.read_text())
    state_hash = case._case_state_hash()
    del data["latest_run_manifest_hash"]
    case.case_json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    old = Case.load(case.root)
    assert old._case_state_hash() == state_hash
    old.save()
    assert json.loads(old.case_json_path.read_text()) == data
    path = _result_json(old)
    path.write_text(path.read_text() + "\n", encoding="utf-8")
    assert old.sign_blockers() == []


def test_unregistered_evidence_blocks_signing(tmp_path: Path) -> None:
    case = make_signable(_case(tmp_path))
    stray = case.evidence_dir / "known" / ".DS_Store"
    stray.write_bytes(b"x")
    assert any("evidence/known/.DS_Store" in b for b in case.sign_blockers())
    stray.unlink()
    assert case.sign_blockers() == []


def test_latest_run_is_current(tmp_path: Path) -> None:
    case = _case(tmp_path)
    assert not case.latest_run_is_current()
    make_signable(case)
    assert case.latest_run_is_current()
    case.set_param("seed", 7)
    assert not case.latest_run_is_current()


# --- malformed seals and case files -----------------------------------------


@pytest.mark.parametrize("raw", [b"[]", b'"x"', b"null", b"\xff\xfe", b"{"])
def test_malformed_signed_json_is_a_broken_seal(tmp_path: Path, raw: bytes) -> None:
    case = _case(tmp_path)
    _sign(case)
    (case.report_dir / "signed.json").write_bytes(raw)
    assert case.verify_seal(signature_key=_KEY).status == "broken"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("scheme", "abc"),
        ("scheme", None),
        ("scheme", []),
        ("scheme", float("inf")),
        ("value", "é"),
        ("value", "\ud800"),
        ("value", 5),
    ],
)
def test_malformed_signature_is_a_broken_seal(tmp_path: Path, field: str, value: Any) -> None:
    case = _case(tmp_path)
    _sign(case)
    path = case.report_dir / "signed.json"
    payload = json.loads(path.read_text())
    payload["signature"][field] = value
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert case.verify_seal(signature_key=_KEY).status == "broken"
    assert not verify_hmac_signature(payload, key=_KEY)


def test_non_string_sealed_hash_is_a_mismatch(tmp_path: Path) -> None:
    case = _case(tmp_path)
    _sign(case)
    path = case.report_dir / "signed.json"
    payload = json.loads(path.read_text()) | {"case_state_hash": 5, "report_html_hash": {"a": 1}}
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert case.verify_seal(signature_key=_KEY).status == "broken"


@pytest.mark.parametrize(
    "raw",
    [
        "{",
        "[]",
        "{}",
        '{"evidence": []}',
        '{"id":"c","title":"t","created_at":"","examiner":"x","recipe":"custom",'
        '"mode":"research","evidence":[]}',
        '{"id":"c","title":"t","created_at":"","examiner":"x","recipe":"custom",'
        '"mode":"research","evidence":{"known":[{"path":5,"sha256":"","tokens":1,"role":"known"}]}}',
    ],
)
def test_malformed_case_json_raises_case_error(tmp_path: Path, raw: str) -> None:
    good = _case(tmp_path, id="good")
    bad = _case(tmp_path, id="bad")
    bad.case_json_path.write_text(raw, encoding="utf-8")
    with pytest.raises(CaseError, match=r"Malformed case\.json"):
        Case.load(bad.root)
    cases, problems = scan_cases(tmp_path / "cases")
    assert [c.record.id for c in cases] == [good.record.id]
    assert [p.name for p, _ in problems] == ["bad"]


# --- rejected settings ------------------------------------------------------


def test_rejected_settings_leave_the_case_unchanged(tmp_path: Path) -> None:
    case = _case(tmp_path)
    case.set_param("seed", 7)
    before = case.record.to_dict()
    study = case.study_yaml_path.read_bytes()
    with pytest.raises(ValidationError):
        case.set_param("seed", "abc")
    with pytest.raises(KeyError):
        case.change_recipe("nope")
    with pytest.raises(ValidationError):
        case.change_recipe("custom", {"methods": [{"id": "m", "kind": "verify"}, {"id": 1}]})
    assert case.record.to_dict() == before
    assert case.study_yaml_path.read_bytes() == study


def test_settings_are_rolled_back_when_the_save_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case(tmp_path)
    before = case.record.to_dict()["overrides"]

    def fail(self: Case) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(Case, "save", fail)
        with pytest.raises(OSError, match="disk full"):
            case.set_param("seed", 7)
    assert case.study_yaml_intact()
    assert case.record.overrides == before
    assert Case.load(case.root).study_yaml_intact()


@pytest.mark.parametrize(
    ("recipe", "target", "current"),
    [
        ("delta_attribution", "features[mfw].top_n", "features[mfw].n"),
        ("imposters_lr", "methods[verify].iterations", "methods[verify].n_iter"),
        ("exploration", "methods[pca].algorithm", "methods[pca].variant"),
    ],
)
def test_outdated_parameter_names_are_refused(
    tmp_path: Path, recipe: str, target: str, current: str
) -> None:
    case = _case(tmp_path, recipe)
    before = case.record.to_dict()["overrides"]
    with pytest.raises(CaseError) as info:
        case.set_param(target, 300)
    assert current in str(info.value)
    assert case.record.overrides == before
    case.set_param(current, "umap" if recipe == "exploration" else 300)


@pytest.mark.parametrize("recipe_id", sorted(RECIPES))
def test_drawer_defaults_match_the_resolved_recipe(recipe_id: str) -> None:
    from bitig.config.schema import StudyConfig
    from bitig.recipes import read_param_target

    study = resolve_recipe(recipe_id, new_case_overrides(recipe_id), corpus_path="evidence")
    study.setdefault("seed", StudyConfig.model_validate(study).seed)
    for field in RECIPES[recipe_id].param_schema:
        assert read_param_target(study, field.target) == field.default, field.target


# --- portability ------------------------------------------------------------


def test_text_files_are_written_with_lf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulates Windows, where text mode translates newlines unless told not to."""
    real = os.fdopen

    def windows_fdopen(fd: int, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if "b" not in mode and kwargs.get("newline") is None:
            kwargs["newline"] = "\r\n"
        return real(fd, mode, *args, **kwargs)

    monkeypatch.setattr(os, "fdopen", windows_fdopen)
    case = _case(tmp_path)
    assert b"\r" not in case.case_json_path.read_bytes()
    entry = case.add_evidence(_text(tmp_path, "a.txt"), role="known", author="A")
    assert entry.path == "evidence/known/a.txt"


# --- runs -------------------------------------------------------------------


def _fake_run(monkeypatch: pytest.MonkeyPatch, during: Callable[[], object]) -> None:
    def run_study(config: Path, *, output_dir: Path, run_name: str, corpus: Any) -> Path:
        run_dir = Path(output_dir) / run_name
        (run_dir / "verify").mkdir(parents=True)
        during()
        return run_dir

    monkeypatch.setattr(case_run, "run_study", run_study)


def test_run_on_a_case_changed_meanwhile_is_a_failed_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _verification_case(tmp_path)
    late = _text(tmp_path, "late.txt")
    _fake_run(
        monkeypatch, lambda: Case.load(case.root).add_evidence(late, role="known", author="Bob")
    )
    outcome = perform_run(case)
    assert outcome.status == "failed"
    assert "not recorded" in outcome.message
    assert [m.method_id for m in outcome.methods] == ["verify"]
    assert not (case.runs_dir / "latest").is_symlink()
    assert Case.load(case.root).record.runs == []


def test_unsaved_run_does_not_move_the_latest_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case(tmp_path)
    (case.runs_dir / "r1").mkdir()

    def fail(self: Case) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(Case, "save", fail)
    with pytest.raises(OSError, match="disk full"):
        case.register_run("r1")
    assert not (case.runs_dir / "latest").is_symlink()


def test_non_utf8_evidence_is_named_in_the_error(tmp_path: Path) -> None:
    case = _verification_case(tmp_path)
    latin = tmp_path / "latin.txt"
    latin.write_bytes("café".encode("latin-1"))
    case.add_evidence(latin, role="known", author="Bob")
    with pytest.raises(CaseError, match=r"evidence/known/latin\.txt is not valid UTF-8"):
        case.build_corpus()
    outcome = perform_run(case)
    assert outcome.status == "failed"
    assert outcome.run_id is None  # no run directory was created


def test_candidate_must_match_the_author_label_exactly(tmp_path: Path) -> None:
    case = _verification_case(tmp_path)
    case.set_param("methods[verify].candidate", "Alice ")
    outcome = perform_run(case)
    assert outcome.status == "blocked"
    assert "'Alice '" in outcome.message
    case.set_param("methods[verify].candidate", "  ")
    assert "Candidate author" in perform_run(case).message


def test_duplicate_document_id_names_the_registered_file(tmp_path: Path) -> None:
    case = _case(tmp_path)
    case.add_evidence(_text(tmp_path, "a.txt"), role="known", author="A")
    with pytest.raises(CaseError, match=r"already registered as evidence/known/a\.txt"):
        case.add_evidence(_text(tmp_path, "a.md"), role="known", author="A")
