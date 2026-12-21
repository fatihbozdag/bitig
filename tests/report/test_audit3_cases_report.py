"""Report content: what a run holds, out-of-date drafts, figures and LR display."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from bitig.cases import Case
from bitig.forensic.verbal_scale import lr_direction, lr_from_values, lr_verbal_rung
from bitig.report.case_report import build_case_report
from bitig.report.render import build_forensic_report, build_report
from bitig.report.scalars import fmt_lr, headline_scalars
from bitig.result import Result

_RUN = "2026-01-01T00-00-00Z"
_PNG = b"\x89PNG\r\n\x1a\n stub"


def _case(tmp_path: Path, recipe: str) -> Case:
    case = Case.create(tmp_path / "c", id="x", title="t", examiner="x", recipe=recipe)
    for name, role, author in (("q", "questioned", None), ("k", "known", "Alice")):
        src = tmp_path / f"{name}.txt"
        src.write_text(f"text {name}", encoding="utf-8")
        case.add_evidence(src, role=role, author=author)  # type: ignore[arg-type]
    return case


def _run(case: Case, results: dict[str, Result], failed: tuple[str, ...] = ()) -> None:
    for method_id, result in results.items():
        result.save(case.runs_dir / _RUN / method_id)
    for method_id in failed:
        (case.runs_dir / _RUN / method_id).mkdir(parents=True)
        (case.runs_dir / _RUN / method_id / "error.txt").write_text(
            "Traceback\nValueError: boom\n", encoding="utf-8"
        )
    case.register_run(_RUN, case_state_hash=case._case_state_hash())


def _html(case: Case) -> str:
    return build_case_report(case).read_text(encoding="utf-8")


def _gi(candidate: str) -> Result:
    return Result(
        method_name="general_imposters_cosine",
        values={"candidate": candidate, "chance": 0.5, "scores": {"q": 0.7}},
    )


# --- case reports -----------------------------------------------------------


def test_delta_result_is_never_described_as_verification(tmp_path: Path) -> None:
    case = _case(tmp_path, "imposters_lr")
    delta = Result(method_name="delta_burrows", values={"attributions": {"q": "Alice"}})
    _run(case, {"delta": delta}, failed=("verify",))
    html = _html(case)
    assert "General Impostors" not in html
    assert "no readable authorship-verification result" in html
    assert "no verification result" in html
    assert "delta (delta_burrows)" in html
    assert "ended with an error: verify" in html


def test_forensic_report_names_the_second_verification(tmp_path: Path) -> None:
    case = _case(tmp_path, "imposters_lr")
    _run(case, {"verify": _gi("Alice"), "verify_bob": _gi("Bob")})
    html = _html(case)
    assert "verify_bob (general_imposters_cosine)" in html
    assert "ended with an error" not in html


def test_research_report_names_other_and_failed_methods(tmp_path: Path) -> None:
    case = _case(tmp_path, "exploration")
    _run(
        case,
        {"hierarchical": Result(method_name="hierarchical"), "pca": Result(method_name="pca")},
        failed=("umap",),
    )
    html = _html(case)
    assert "pca (pca)" in html
    assert "hierarchical (" not in html
    assert "ended with an error: umap" in html


def test_single_method_report_has_no_other_methods_section(tmp_path: Path) -> None:
    case = _case(tmp_path, "imposters_lr")
    _run(case, {"verify": _gi("Alice")})
    assert "Other methods in this run" not in _html(case)


@pytest.mark.parametrize(
    "result",
    [
        Result(method_name="delta_burrows", values={"attributions": {"q": "Alice"}}),
        Result(
            method_name="bayesian_authorship",
            values={
                "document_ids": ["q", "k"],
                "predictions": np.array(["Alice", "Alice"], dtype=object),
            },
        ),
    ],
)
def test_research_report_shows_the_nearest_candidates(tmp_path: Path, result: Result) -> None:
    case = _case(tmp_path, "delta_attribution")
    _run(case, {"m": result})
    html = _html(case)
    assert "<td>q</td><td>questioned</td><td>Alice</td>" in html
    assert "uncalibrated" in html


def test_research_report_shows_the_zeta_words(tmp_path: Path) -> None:
    case = _case(tmp_path, "zeta_contrast")
    zeta = Result(
        method_name="ZetaClassic",
        values={"group_a": "Alice", "group_b": "Bob"},
        tables=[pd.DataFrame({"word": ["garden"], "zeta": [0.5]}), pd.DataFrame()],
    )
    _run(case, {"zeta": zeta})
    html = _html(case)
    assert "garden (0.5)" in html
    assert "<td>Bob</td><td>—</td>" in html


def test_resubstitution_accuracy_is_labelled_in_sample(tmp_path: Path) -> None:
    result = Result(method_name="bayesian_authorship", values={"resubstitution_accuracy": 1.0})
    label = headline_scalars(_case(tmp_path, "bayesian"), result)[0][0]
    assert label == "resubstitution accuracy (in-sample)"


def test_research_report_text(tmp_path: Path) -> None:
    case = _case(tmp_path, "delta_attribution")
    _run(case, {"delta": Result(method_name="delta_burrows")})
    html = _html(case)
    assert "polish pass" not in html
    assert html.count("Result derived via") == 1
    for entry in case.record.evidence.all_files():
        assert entry.sha256[:12] in html


@pytest.mark.parametrize("recipe", ["imposters_lr", "delta_attribution"])
def test_draft_warns_when_the_case_changed_after_the_run(tmp_path: Path, recipe: str) -> None:
    case = _case(tmp_path, recipe)
    assert "Results out of date" not in _html(case)  # no run yet
    _run(case, {"verify": _gi("Alice")})
    assert "Results out of date" not in _html(case)
    late = tmp_path / "q2.txt"
    late.write_text("more", encoding="utf-8")
    case.add_evidence(late, role="questioned")
    assert "Results out of date" in _html(case)


# --- LR display -------------------------------------------------------------


@pytest.mark.parametrize("log_lr", [400, -400])
def test_extreme_log_lr_keeps_rung_direction_and_true_exponent(tmp_path: Path, log_lr: int) -> None:
    lr = lr_from_values({"log_lr": log_lr})
    assert lr_verbal_rung(lr) == "extremely strong support"
    assert lr_direction(lr) == ("prosecution" if log_lr > 0 else "defence")
    assert fmt_lr({"log_lr": log_lr}) == f"10^{log_lr}"
    case = _case(tmp_path, "imposters_lr")
    _run(case, {"verify": Result(method_name="calibrated", values={"log_lr": log_lr})})
    assert f"10^{log_lr}" in _html(case)


@pytest.mark.parametrize("number", [np.float32(50), np.int64(50), np.float64(50), 50])
def test_numpy_scalars_are_lrs(number: Any) -> None:
    assert lr_from_values({"lr": number}) == 50.0
    assert fmt_lr({"lr": number}) == "50"


@pytest.mark.parametrize(
    "value", [True, np.bool_(True), "50", None, float("nan"), np.float32("nan")]
)
def test_non_numbers_are_not_lrs(value: Any) -> None:
    assert lr_from_values({"lr": value}) is None
    assert lr_from_values({"log_lr": value}) is None


def _forensic_html(tmp_path: Path, summary: dict[str, Any]) -> str:
    Result(method_name="general_impostors").save(tmp_path / "res" / "m")
    out = build_forensic_report(
        tmp_path / "res",
        output=tmp_path / "r.html",
        lr_summaries={"general_impostors": summary},
    )
    return out.read_text(encoding="utf-8")


def test_only_the_supplied_lr_form_is_printed(tmp_path: Path) -> None:
    only_lr = _forensic_html(tmp_path, {"lr": "50"})
    assert 'Likelihood ratio:</strong> <span class="lr-value">50</span>' in only_lr
    assert "<sub>10</sub>-LR:" not in only_lr
    only_log = _forensic_html(tmp_path, {"log_lr": 0.0})
    assert '-LR:</strong> <span class="lr-value">0.0</span></p>' in only_log
    assert "Likelihood ratio:" not in only_log
    both = _forensic_html(tmp_path, {"lr": "50", "log_lr": "1.7"})
    assert '<span class="lr-value">1.7</span>\n(Likelihood ratio: <span' in both


def test_unmatched_lr_summary_key_warns(tmp_path: Path) -> None:
    Result(method_name="general_imposters_cosine").save(tmp_path / "res" / "m")
    with pytest.warns(UserWarning, match=r"general_impostors.*general_imposters_cosine"):
        build_forensic_report(
            tmp_path / "res",
            output=tmp_path / "r.html",
            lr_summaries={"general_impostors": {"lr": "50"}},
        )


# --- bitig report / build_forensic_report -----------------------------------


def _run_dir(tmp_path: Path) -> Path:
    run = tmp_path / "my run"
    Result(
        method_name="general_imposters_cosine",
        values={
            "candidate": "Alice",
            "chance": 0.5,
            "scores": {"q": 0.8125},
            "matrix": np.zeros((3, 3)),
        },
    ).save(run / "verify")
    (run / "verify" / "scores (1).png").write_bytes(_PNG)
    (run / "delta").mkdir()
    (run / "delta" / "error.txt").write_text("Traceback\nValueError: <boom>\n", encoding="utf-8")
    return run


def test_html_reports_show_values_failures_and_embedded_figures(tmp_path: Path) -> None:
    run = _run_dir(tmp_path)
    for build in (build_report, build_forensic_report):
        html = build(run, output=tmp_path / "out" / "r.html").read_text(encoding="utf-8")
        assert "<td>chance</td><td>0.5</td>" in html
        assert "<td>q</td><td>0.8125</td>" in html
        assert "result.json: matrix" in html
        assert "<strong>delta</strong>: ValueError: &lt;boom&gt;" in html
        assert re.findall(r'<img[^>]* src="([^"]{22})', html) == ["data:image/png;base64,"]
        assert str(tmp_path) not in html


def test_markdown_report_links_figures_relative_to_the_output(tmp_path: Path) -> None:
    run = _run_dir(tmp_path)
    out = build_report(run, output=tmp_path / "out" / "r.md", format="md")
    text = out.read_text(encoding="utf-8")
    assert "](../my%20run/verify/scores%20%281%29.png)" in text
    assert "| q | 0.8125 |" in text
    assert "- **delta**: ValueError: <boom>" in text
    assert str(tmp_path) not in text


def test_report_values_survive_odd_result_files(tmp_path: Path) -> None:
    values = {"none": None, "empty": [], "flag": True, "long": "x" * 500, "mixed": {"a": [1]}}
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "result.json").write_text(
        json.dumps({"method_name": "m", "values": values}), encoding="utf-8"
    )
    html = build_report(tmp_path / "r", output=tmp_path / "o.html").read_text(encoding="utf-8")
    assert "<td>flag</td><td>yes</td>" in html
    assert "result.json: long, mixed." in html
