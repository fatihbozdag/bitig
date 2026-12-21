"""Behaviour that spans modules: shared delta table, install probes, empty features, CLI text."""

from __future__ import annotations

import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from bitig import CategorizedCharNgramExtractor, Corpus, Document
from bitig.case_run import perform_run
from bitig.cases import Case
from bitig.cli import app
from bitig.forensic.distortion import distort_text
from bitig.io import load_corpus
from bitig.methods.delta import DELTA_VARIANTS

_MINI = Path(__file__).parent / "fixtures" / "mini_corpus"
runner = CliRunner()


@pytest.mark.parametrize("name", [*sorted(DELTA_VARIANTS), "argamon"])
def test_cli_accepts_every_delta_spelling(name: str) -> None:
    args = ["delta", str(_MINI), "-m", str(_MINI / "metadata.tsv"), "--method", name]
    result = runner.invoke(app, [*args, "--mfw", "20", "--mfw-min", "1"])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("name", sorted(DELTA_VARIANTS))
def test_delta_refuses_a_matrix_without_features(name: str) -> None:
    with pytest.raises(ValueError, match="no features left"):
        DELTA_VARIANTS[name]().fit(np.empty((4, 0)), np.array(["a", "a", "b", "b"]))


def test_import_bitig_does_not_import_pymc() -> None:
    code = "import sys, bitig; sys.exit('pymc' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_categorized_ngrams_refuse_an_unknown_scale() -> None:
    corpus = Corpus(documents=[Document(id="a", text="the cat sat", metadata={})])
    with pytest.raises(ValueError, match="scale must be one of"):
        CategorizedCharNgramExtractor(n=3, scale="zscores").fit(corpus)  # type: ignore[arg-type]


def test_distortion_language_is_case_insensitive() -> None:
    assert distort_text("der Hund", language="DE") == distort_text("der Hund", language="de")


def test_undecodable_text_names_the_file(tmp_path: Path) -> None:
    (tmp_path / "bad.txt").write_bytes(b"caf\xe9")
    with pytest.raises(ValueError, match=r"bad\.txt is not valid utf-8"):
        load_corpus(tmp_path)


def test_markdown_report_gets_a_markdown_name(tmp_path: Path, monkeypatch) -> None:
    run = tmp_path / "run" / "m"
    run.mkdir(parents=True)
    (run / "result.json").write_text('{"method_name": "m", "params": {}, "values": {"x": 1}}')
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["report", "run", "--format", "md"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "report.md").is_file()
    assert not (tmp_path / "report.html").exists()


def test_init_on_a_used_folder_names_the_cli_option(tmp_path: Path) -> None:
    (tmp_path / "x.txt").write_text("x")
    result = runner.invoke(app, ["init", "p", "--target", str(tmp_path)])
    assert result.exit_code == 1
    assert "--force" in result.output


def test_builtin_recipe_runs_without_unusable_warning(tmp_path: Path) -> None:
    case = Case.create(tmp_path, id="c", title="t", examiner="x", recipe="imposters_lr")
    case.add_evidence(_MINI / "alice_two.txt", role="questioned")
    case.add_evidence(_MINI / "alice_one.txt", role="known", author="Alice")
    case.add_evidence(_MINI / "bob_one.txt", role="known", author="Bob")
    case.set_param("methods[verify].candidate", "Alice")
    case.set_param("methods[verify].n_iter", 5)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert perform_run(case).status == "succeeded"
    assert not [w for w in caught if "not used by this kind" in str(w.message)]


def test_custom_editor_text_leaves_targets_open(tmp_path: Path) -> None:
    case = Case.create(tmp_path, id="c", title="t", examiner="x", recipe="imposters_lr")
    case.add_evidence(_MINI / "alice_two.txt", role="questioned")
    study = case.resolved_study_dict(fill_targets=False)
    assert "target_ids" not in str(study)
