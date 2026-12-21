"""`bitig run`: refusals, warnings, overwrite order and what each method records."""

from __future__ import annotations

import inspect
import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from bitig.cli import app
from bitig.config import load_config, resolve_config
from bitig.config.schema import StudyConfig
from bitig.runner import failed_methods, run_study, validate_study_params

_MFW = {"id": "mfw", "type": "mfw", "n": 20}
_COUNTS = {"id": "counts", "type": "mfw", "n": 20, "scale": "none"}
_PUNCT = {"id": "punct", "type": "punctuation"}
_DELTA = {"id": "d", "kind": "delta", "features": "mfw", "group_by": "author"}
_CLASSIFY = {
    "id": "c",
    "kind": "classify",
    "features": "mfw",
    "group_by": "author",
    "cv": {"kind": "leave_one_text_out"},
}
_WORDS = {
    "A": "upon the whole while there is much to say of the matter ",
    "B": "whilst on the other hand a few of these men and by law ",
}


def _corpus(tmp_path: Path, unlabelled: int = 0) -> Path:
    """Three texts each by A and B, plus ``unlabelled`` texts with a blank author cell."""
    folder = tmp_path / "corpus"
    folder.mkdir(exist_ok=True)
    rows = ["filename\tauthor\ttopic"]
    for author, words in _WORDS.items():
        for i in range(3):
            (folder / f"{author}{i}.txt").write_text((words * (5 + i)).strip() + ".")
            rows.append(f"{author}{i}.txt\t{author}\tt{i}")
    for i in range(unlabelled):
        (folder / f"q{i}.txt").write_text(_WORDS["A"] * 6)
        rows.append(f"q{i}.txt\t\tt0")
    (folder / "metadata.tsv").write_text("\n".join(rows) + "\n")
    return folder


def _study(tmp_path: Path, folder: Path | None, methods: list[dict], **extra: Any) -> Path:
    study: dict[str, Any] = {
        "name": "t",
        "features": [_MFW],
        "methods": methods,
        "output": {"dir": str(tmp_path / "out"), "timestamp": False},
    }
    if folder is not None:
        study["corpus"] = {"path": str(folder), "metadata": str(folder / "metadata.tsv")}
    study.update(extra)
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(study), encoding="utf-8")
    return path


def _values(run_dir: Path, method_id: str) -> dict[str, Any]:
    payload = json.loads((run_dir / method_id / "result.json").read_text(encoding="utf-8"))
    return dict(payload["values"])


def _cfg(features: list[dict], methods: list[dict]) -> StudyConfig:
    return StudyConfig.model_validate(
        {"corpus": {"path": "x"}, "features": features, "methods": methods}
    )


# --- overwrite ---------------------------------------------------------------


def test_failed_overwrite_keeps_the_previous_run(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    run_dir = run_study(_study(tmp_path, corpus, [_DELTA]))
    before = (run_dir / "d" / "result.json").read_bytes()
    bad = _study(
        tmp_path, corpus, [_DELTA], corpus={"path": str(corpus), "metadata": str(tmp_path / "no")}
    )
    with pytest.raises(FileNotFoundError):
        run_study(bad, overwrite=True)
    assert (run_dir / "d" / "result.json").read_bytes() == before
    assert (run_dir / "resolved_config.json").is_file()


def test_failed_load_leaves_no_empty_run_folder(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    study = _study(tmp_path, corpus, [_DELTA], corpus={"path": str(tmp_path / "nowhere")})
    with pytest.raises(NotADirectoryError):
        run_study(study, run_name="r1")
    assert not (tmp_path / "out" / "r1").exists()

    mine = tmp_path / "out" / "mine"
    mine.mkdir()
    with pytest.raises(NotADirectoryError):
        run_study(study, run_name="mine")
    assert mine.is_dir()  # the folder was there before the run


# --- refused studies ---------------------------------------------------------


@pytest.mark.parametrize(
    "bad_id", ["exp/one", "../../escaped", "a\\b", "", " ", ".", "..", "resolved_config.json"]
)
def test_method_id_must_be_a_plain_folder_name(bad_id: str) -> None:
    with pytest.raises(ValueError, match="plain folder name"):
        validate_study_params(_cfg([_MFW], [{**_DELTA, "id": bad_id}]))


def test_repeated_ids_are_refused() -> None:
    with pytest.raises(ValueError, match="method id 'd' is used 2 times"):
        validate_study_params(_cfg([_MFW], [_DELTA, {**_DELTA, "variant": "cosine"}]))
    with pytest.raises(ValueError, match="feature id 'mfw' is used 2 times"):
        validate_study_params(_cfg([_MFW, {**_MFW, "n": 5}], [_DELTA]))


def test_study_without_corpus_path_is_refused(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(_corpus(tmp_path))  # a folder that does hold .txt files
    with pytest.raises(ValueError, match=r"corpus\.path is required"):
        run_study(_study(tmp_path, None, [_DELTA]))
    assert not (tmp_path / "out").exists()


def test_study_without_methods_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no methods"):
        run_study(_study(tmp_path, _corpus(tmp_path), []))
    assert not (tmp_path / "out").exists()


def test_filter_that_matches_nothing_is_refused(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path)
    section = {
        "path": str(corpus),
        "metadata": str(corpus / "metadata.tsv"),
        "filter": {"topic": 1},
    }
    with pytest.raises(ValueError, match="matched no documents"):
        run_study(_study(tmp_path, corpus, [_DELTA], corpus=section))


@pytest.mark.parametrize("features", [None, [], "typo", ["typo"]])
@pytest.mark.parametrize("kind", ["delta", "reduce", "cluster", "bayesian", "classify"])
def test_missing_feature_reference_is_explained(tmp_path: Path, kind: str, features: Any) -> None:
    method = {"id": "m", "kind": kind, "features": features, "group_by": "author"}
    run_dir = run_study(_study(tmp_path, _corpus(tmp_path), [method]))
    error = failed_methods(run_dir)["m"]
    assert error.startswith(f"ValueError: method 'm' ({kind}) needs `features:`")
    assert "defined: ['mfw']" in error


def test_classify_names_unlabelled_documents(tmp_path: Path) -> None:
    run_dir = run_study(_study(tmp_path, _corpus(tmp_path, unlabelled=2), [_CLASSIFY]))
    error = failed_methods(run_dir)["c"]
    assert error.startswith("ValueError") and "['q0', 'q1']" in error and "'author'" in error


def test_classify_requires_group_by(tmp_path: Path) -> None:
    method = {k: v for k, v in _CLASSIFY.items() if k != "group_by"}
    run_dir = run_study(_study(tmp_path, _corpus(tmp_path), [method]))
    assert "requires group_by" in failed_methods(run_dir)["c"]


# --- warnings ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "needle"),
    [
        ({**_DELTA, "cv": {"kind": "loao", "groups_from": "topic"}}, "`cv` is only used"),
        ({**_CLASSIFY, "cv": {"kind": "stratified", "groups_from": "topic"}}, "groups_from"),
        ({**_DELTA, "features": ["mfw", "other"]}, r"only the first .* \['other'\]"),
        ({"id": "t", "kind": "consensus", "features": "mfw"}, "`features` is not used"),
        ({"id": "t", "kind": "consensus", "group_by": "author"}, "`group_by` is not used"),
    ],
)
def test_keys_that_do_not_apply_are_warned_about(method: dict, needle: str) -> None:
    with pytest.warns(UserWarning, match=needle):
        validate_study_params(_cfg([_MFW], [method]))


@pytest.mark.parametrize("kind", ["delta", "reduce", "cluster"])
@pytest.mark.parametrize(
    "feature",
    [_COUNTS, _PUNCT, {"id": "fw", "type": "function_word"}, {"id": "ch", "type": "char_ngram"}],
)
def test_raw_counts_are_warned_about(kind: str, feature: dict) -> None:
    cfg = _cfg([feature], [{"id": "m", "kind": kind, "features": feature["id"]}])
    with pytest.warns(UserWarning, match="raw counts"):
        validate_study_params(cfg)


def test_ordinary_studies_do_not_warn() -> None:
    cfg = _cfg(
        [
            _MFW,
            _COUNTS,
            {"id": "fw", "type": "function_word", "scale": "zscore"},
            {"id": "read", "type": "readability"},
        ],
        [
            _DELTA,
            {**_CLASSIFY, "cv": {"kind": "loao", "groups_from": "topic"}},
            {"id": "b", "kind": "bayesian", "features": "counts", "group_by": "author"},
            {"id": "r", "kind": "reduce", "features": "read", "group_by": "author"},
            {"id": "f", "kind": "cluster", "features": "fw"},
            {"id": "z", "kind": "zeta", "group_by": "author"},
        ],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        validate_study_params(cfg)


# --- recorded results --------------------------------------------------------


def test_feature_hash_only_for_methods_that_read_the_feature(tmp_path: Path) -> None:
    zeta = {"id": "z", "kind": "zeta", "features": "mfw", "group_by": "author", "min_df": 1}
    run_dir = run_study(_study(tmp_path, _corpus(tmp_path), [_DELTA, zeta]))
    assert failed_methods(run_dir) == {}

    def recorded(method_id: str) -> str | None:
        payload = json.loads((run_dir / method_id / "result.json").read_text(encoding="utf-8"))
        return payload["provenance"]["feature_hash"]

    assert recorded("d")
    assert recorded("z") is None


def test_delta_stores_ids_and_labels_of_its_predictions(tmp_path: Path) -> None:
    run_dir = run_study(_study(tmp_path, _corpus(tmp_path, unlabelled=1), [_DELTA]))
    values = _values(run_dir, "d")
    assert values["document_ids"] == ["A0", "A1", "A2", "B0", "B1", "B2"]
    y_true = values["y_true"]["__ndarray__"]
    preds = values["predictions"]["__ndarray__"]
    assert y_true == ["A"] * 3 + ["B"] * 3
    assert values["resubstitution_accuracy"] == np.mean(np.array(y_true) == np.array(preds))
    assert set(values["attributions"]) == {"q0"}


def test_classify_stores_ids_and_macro_f1(tmp_path: Path) -> None:
    from sklearn.metrics import f1_score

    run_dir = run_study(_study(tmp_path, _corpus(tmp_path), [_CLASSIFY]))
    values = _values(run_dir, "c")
    assert values["document_ids"] == ["A0", "A1", "A2", "B0", "B1", "B2"]
    y_true, preds = values["y_true"]["__ndarray__"], values["predictions"]["__ndarray__"]
    assert values["macro_f1"] == pytest.approx(f1_score(y_true, preds, average="macro"))


# --- default figures ---------------------------------------------------------


def test_unlabelled_documents_are_not_an_author_called_none(tmp_path: Path, monkeypatch) -> None:
    import bitig.viz.mpl as viz

    seen: dict[str, Any] = {}

    def spy(name: str) -> None:
        original = getattr(viz, name)

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            seen[name] = (args, kwargs)
            return original(*args, **kwargs)

        monkeypatch.setattr(viz, name, wrapper)

    for name in ("plot_confusion_matrix", "plot_scatter_2d", "plot_pca_biplot"):
        spy(name)
    methods = [
        {"id": "b", "kind": "bayesian", "features": "counts", "group_by": "author"},
        {"id": "p", "kind": "reduce", "features": "mfw", "group_by": "author"},
    ]
    study = _study(tmp_path, _corpus(tmp_path, unlabelled=1), methods, features=[_MFW, _COUNTS])
    assert failed_methods(run_study(study)) == {}

    truth, preds = seen["plot_confusion_matrix"][0][:2]
    assert sorted(set(truth)) == ["A", "B"]
    assert len(truth) == len(preds) == 6
    for name in ("plot_scatter_2d", "plot_pca_biplot"):
        assert seen[name][1]["groups"] == ["A"] * 3 + ["B"] * 3 + ["unlabelled"]


@pytest.mark.skipif(
    "auto_select" not in inspect.signature(matplotlib.get_backend).parameters,
    reason="the backend is only restored on matplotlib >= 3.10",
)
def test_run_restores_the_callers_matplotlib_backend(tmp_path: Path) -> None:
    before = matplotlib.get_backend()
    study = _study(tmp_path, _corpus(tmp_path), [_DELTA])
    try:
        matplotlib.use("svg")
        run_dir = run_study(study)
        assert matplotlib.get_backend().lower() == "svg"
        assert (run_dir / "d" / "confusion_matrix.png").is_file()
    finally:
        matplotlib.use(before)


# --- config files and the CLI ------------------------------------------------


def test_config_must_be_a_mapping(tmp_path: Path) -> None:
    path = tmp_path / "list.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(path)
    with pytest.raises(ValueError, match="mapping"):
        resolve_config(config_file=path, cli_overrides={"seed": 1})


@pytest.mark.parametrize(
    ("body", "needle"),
    [
        ("- a\n", "mapping"),
        ("name: a: b\n", "mapping values are not allowed"),
        ("corpus: {path: nowhere}\nmethods: [{id: d, kind: delta}]\n", "NotADirectoryError"),
        ("", "corpus.path is required"),
        ("corpus: {path: .}\n", "no methods"),
    ],
)
def test_cli_reports_broken_studies_without_a_traceback(
    tmp_path: Path, monkeypatch, body: str, needle: str
) -> None:
    monkeypatch.chdir(tmp_path)
    Path("study.yaml").write_text(body, encoding="utf-8")
    Path("stray.txt").write_text("text", encoding="utf-8")
    result = CliRunner().invoke(app, ["run", "study.yaml"])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "error:" in result.output and needle in result.output
