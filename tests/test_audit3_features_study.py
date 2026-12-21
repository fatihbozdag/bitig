"""`bitig run` with feature settings that used to fail or pass silently."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from bitig.cli import app


def _run(tmp_path: Path, corpus: Path, feature: dict[str, Any]) -> Any:
    study = {
        "seed": 42,
        "corpus": {"path": str(corpus), "metadata": str(corpus / "metadata.tsv")},
        "features": [{"id": "f", **feature}],
        "methods": [
            {
                "id": "m",
                "kind": "classify",
                "features": "f",
                "group_by": "author",
                "params": {"estimator": "logreg"},
                "cv": {"kind": "stratified", "folds": 2},
            }
        ],
        "output": {"dir": str(tmp_path / "runs"), "timestamp": False},
    }
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(study, sort_keys=False), encoding="utf-8")
    return CliRunner().invoke(app, ["run", str(path)])


@pytest.mark.parametrize(
    "feature",
    [
        {"type": "lexical_diversity", "indices": ["ttr", "yules_k"]},
        {"type": "word_ngram", "n": [1, 2]},
    ],
    ids=lambda f: f["type"],
)
def test_classify_accepts_list_valued_feature_parameters(
    tmp_path: Path, mini_corpus_dir: Path, feature: dict[str, Any]
) -> None:
    result = _run(tmp_path, mini_corpus_dir, feature)
    assert result.exit_code == 0, result.output


def test_misspelled_scale_fails_the_run(tmp_path: Path, mini_corpus_dir: Path) -> None:
    result = _run(tmp_path, mini_corpus_dir, {"type": "mfw", "scale": "z-score"})
    assert result.exit_code == 1
    assert "scale must be one of" in " ".join(result.output.split())
