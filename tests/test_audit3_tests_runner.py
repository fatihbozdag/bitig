"""Runner paths for ``corpus.filter`` and ``cv.kind: loao``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from bitig.runner import run_study

_FED = Path(__file__).parent / "fixtures" / "federalist"


def _run(tmp_path: Path, corpus: dict[str, Any], method: dict[str, Any]) -> dict[str, Any]:
    study = {
        "seed": 42,
        "preprocess": {"language": "en", "spacy": {}},
        "corpus": corpus,
        "features": [{"id": "feat1", "type": "mfw", "params": {"n": 50}}],
        "methods": [{"id": "m", "features": "feat1", **method}],
        "output": {"dir": str(tmp_path / "runs"), "timestamp": False},
    }
    cfg = tmp_path / "study.yaml"
    cfg.write_text(yaml.safe_dump(study, sort_keys=False), encoding="utf-8")
    run_dir = run_study(cfg, output_dir=tmp_path / "runs", run_name="r")
    result: dict[str, Any] = json.loads((run_dir / "m" / "result.json").read_text(encoding="utf-8"))
    return result


def test_corpus_filter_limits_the_analysed_documents(tmp_path: Path) -> None:
    result = _run(
        tmp_path,
        {
            "path": str(_FED),
            "metadata": str(_FED / "metadata.tsv"),
            "filter": {"role": "train"},
        },
        {"kind": "reduce", "params": {"variant": "pca", "n_components": 2}},
    )
    ids = result["values"]["document_ids"]
    assert len(ids) == 12
    assert "fed_49" not in ids


def test_classify_with_loao_groups_that_cross_authors(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    words = {"A": "the ship upon the sea", "B": "a house while on land"}
    topics = {"t0": "trade money market", "t1": "law court judge"}
    rows = ["filename\tauthor\ttopic"]
    for author, style in words.items():
        for i in range(4):
            topic = f"t{i % 2}"
            name = f"{author}{i}.txt"
            text = " ".join([style] * (5 + i) + [topics[topic]] * 3)
            (corpus_dir / name).write_text(text, encoding="utf-8")
            rows.append(f"{name}\t{author}\t{topic}")
    metadata = corpus_dir / "metadata.tsv"
    metadata.write_text("\n".join(rows) + "\n", encoding="utf-8")

    result = _run(
        tmp_path,
        {"path": str(corpus_dir), "metadata": str(metadata)},
        {
            "kind": "classify",
            "group_by": "author",
            "cv": {"kind": "loao", "groups_from": "topic"},
            "params": {"estimator": "logreg"},
        },
    )
    # The two styles share no word, so each held-out topic is classified without error.
    assert result["values"]["accuracy"] == 1.0
