"""Problems found while reviewing the third audit's fixes."""

from __future__ import annotations

import json
import os
import warnings
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

import bitig.cases as cases_module
from bitig.case_run import perform_run
from bitig.cases import Case
from bitig.cli import app
from bitig.config.schema import StudyConfig
from bitig.corpus import Corpus, Document
from bitig.features import LexicalDiversityExtractor, ReadabilityExtractor, WordNgramExtractor
from bitig.methods.classify import build_classifier, cross_validate_bitig
from bitig.methods.zeta import ZetaClassic
from bitig.preprocess.pipeline import SpacyPipeline
from bitig.report import build_forensic_report
from bitig.report.case_report import ReportRendererError, build_case_report
from bitig.result import Result
from bitig.runner import run_study, validate_study_params
from tests._signable import make_signable

_MINI = Path(__file__).parent / "fixtures" / "mini_corpus"
runner = CliRunner()


def _case(tmp_path: Path, recipe: str = "exploration") -> Case:
    return Case.create(tmp_path / "cases", id="c", title="t", examiner="x", recipe=recipe)


def _interrupt_after_replacing_case_json(monkeypatch: pytest.MonkeyPatch) -> None:
    real = os.replace

    def replace(src: object, dst: object) -> None:
        real(src, dst)  # type: ignore[arg-type]
        if str(dst).endswith("case.json"):
            raise KeyboardInterrupt

    monkeypatch.setattr(cases_module.os, "replace", replace)


# --- cases --------------------------------------------------------------------


def test_backslash_paths_from_windows_count_as_registered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = make_signable(_case(tmp_path))
    entry = case.record.evidence.known[0]
    stored = entry.path
    entry.path = stored.replace("/", "\\")
    # What Windows does when it resolves the stored text; POSIX has no such separator.
    (case.root / entry.path).symlink_to(case.root / stored)
    assert case.unregistered_evidence_files() == []


def test_interrupt_after_save_keeps_the_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case(tmp_path)
    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        _interrupt_after_replacing_case_json(m)
        case.add_evidence(_MINI / "alice_one.txt", role="questioned")
    assert not Case.load(case.root).verify_custody()
    assert len(Case.load(case.root).record.evidence.questioned) == 1


def test_interrupt_after_save_keeps_the_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case(tmp_path)
    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        _interrupt_after_replacing_case_json(m)
        case.set_param("features[mfw].n", 77)
    assert Case.load(case.root).study_yaml_intact()


def test_interrupt_after_signing_keeps_the_seal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = make_signable(_case(tmp_path))
    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        _interrupt_after_replacing_case_json(m)
        case.mark_signed()
    assert Case.load(case.root).verify_seal().status == "unsigned"


def test_verify_prints_unprintable_names_and_reports_tampering(tmp_path: Path) -> None:
    case = make_signable(_case(tmp_path))
    case.mark_signed()
    signed = case.root / "report" / "signed.json"
    payload = json.loads(signed.read_text("utf-8"))
    payload["run_manifest"]["\ud800"] = "0"
    signed.write_text(json.dumps(payload), "utf-8")
    result = runner.invoke(app, ["case", "verify", "c", "--cases-dir", str(tmp_path / "cases")])
    assert result.exit_code == 2, result.output


def test_export_from_a_handle_opened_before_signing_is_refused(tmp_path: Path) -> None:
    root = make_signable(_case(tmp_path)).root
    stale = Case.load(root)
    Case.load(root).mark_signed()
    with pytest.raises(ReportRendererError, match="signed after it was opened"):
        build_case_report(stale)


def test_forensic_lr_report_explains_attributions(tmp_path: Path) -> None:
    (tmp_path / "d").mkdir()
    Result(method_name="delta_burrows", values={"attributions": {"q": "A"}}).to_json(
        tmp_path / "d" / "result.json"
    )
    out = build_forensic_report(tmp_path, output=tmp_path / "r.html")
    text = " ".join(out.read_text("utf-8").split())
    assert "nearest of the supplied candidates" in text


# --- studies ------------------------------------------------------------------


def _messages(features: list[dict], method: dict) -> list[str]:
    cfg = StudyConfig.model_validate(
        {"corpus": {"path": "x"}, "features": features, "methods": [method]}
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validate_study_params(cfg)
    return [str(w.message) for w in caught]


def test_raw_counts_warning_only_where_length_matters() -> None:
    raw = [{"id": "f", "type": "mfw", "scale": "none"}]
    delta = {"id": "d", "kind": "delta", "features": "f", "group_by": "author"}
    assert _messages(raw, delta)
    assert not _messages(raw, {**delta, "variant": "cosine"})
    cluster = {"id": "c", "kind": "cluster", "features": "f", "metric": "cosine"}
    assert _messages(raw, {**cluster, "linkage": "ward"})
    assert not _messages(raw, {**cluster, "linkage": "average"})


def test_raw_counts_advice_can_be_followed() -> None:
    method = {"id": "p", "kind": "reduce", "features": "f"}
    (message,) = _messages([{"id": "f", "type": "punctuation"}], method)
    assert "scale: zscore" not in message


@pytest.mark.parametrize("change", [{"features": "typo"}, {"variant": "nope"}])
def test_overwrite_with_a_broken_reference_keeps_the_old_results(
    tmp_path: Path, change: dict[str, str]
) -> None:
    study = {
        "corpus": {"path": str(_MINI), "metadata": str(_MINI / "metadata.tsv")},
        "features": [{"id": "m", "type": "mfw", "n": 20, "scale": "zscore"}],
        "methods": [{"id": "d", "kind": "delta", "features": "m", "group_by": "author"}],
    }
    path = tmp_path / "study.yaml"
    path.write_text(yaml.safe_dump(study))
    run_dir = run_study(path, output_dir=tmp_path / "out", run_name="r")
    study["methods"][0].update(change)  # type: ignore[attr-defined]
    path.write_text(yaml.safe_dump(study))
    with pytest.raises(ValueError, match=r"typo|nope"):
        run_study(path, output_dir=tmp_path / "out", run_name="r", overwrite=True)
    assert (run_dir / "d" / "result.json").is_file()


# --- CLI ----------------------------------------------------------------------


def _corpus_with_unlabelled(tmp_path: Path, rows: str) -> list[str]:
    for name in ("alice_one", "alice_two", "bob_one", "bob_two"):
        (tmp_path / f"{name}.txt").write_text((_MINI / f"{name}.txt").read_text("utf-8"), "utf-8")
    (tmp_path / "Q.txt").write_text("some other text", "utf-8")
    (tmp_path / "m.tsv").write_text("filename\tauthor\trole\n" + rows, "utf-8")
    return [str(tmp_path), "-m", str(tmp_path / "m.tsv")]


_LABELLED = "alice_one.txt\tA\ttrain\nalice_two.txt\tA\ttrain\nbob_one.txt\tB\ttrain\nbob_two.txt\tB\ttrain\n"


@pytest.mark.parametrize("last", ["Q.txt\n", "Q.txt\t\ttest\n"])
def test_zeta_with_named_groups_ignores_unlabelled_documents(tmp_path: Path, last: str) -> None:
    args = _corpus_with_unlabelled(tmp_path, _LABELLED + last)
    result = runner.invoke(app, ["zeta", *args, "--group-a", "A", "--group-b", "B"])
    assert result.exit_code == 0, result.output


def test_blank_column_is_not_called_missing(tmp_path: Path) -> None:
    rows = _LABELLED.replace("\tA\t", "\t\t").replace("\tB\t", "\t\t") + "Q.txt\n"
    args = _corpus_with_unlabelled(tmp_path, rows)
    # A short row keeps the column name in that document's metadata.
    result = runner.invoke(app, ["zeta", *args])
    assert result.exit_code == 1
    assert "is blank for all" in " ".join(result.output.split())


# --- features and methods -----------------------------------------------------

_DOCS = Corpus(documents=[Document(id=str(i), text="the cat sat. " * 9, metadata={}) for i in "ab"])


@pytest.mark.parametrize("cls", [LexicalDiversityExtractor, ReadabilityExtractor])
@pytest.mark.parametrize("indices", [{"ttr"}, np.array(["ttr"]), (x for x in ["ttr"])])
def test_indices_must_be_a_list_or_tuple(cls: type, indices: object) -> None:
    with pytest.raises(TypeError, match="indices must be a list or tuple"):
        cls(indices=indices).fit(_DOCS)


@pytest.mark.parametrize("n", [[1.5, 2], ["1", "2"], (1.9, 2.9)])
def test_ngram_range_needs_whole_numbers(n: object) -> None:
    with pytest.raises(ValueError, match="whole numbers"):
        WordNgramExtractor(n=n).fit(_DOCS)  # type: ignore[arg-type]


def test_zeta_treats_rounding_noise_as_a_tie(monkeypatch: pytest.MonkeyPatch) -> None:
    docs = [
        ("a1", "zulu alpha", "A"),
        ("a2", "zulu alpha", "A"),
        ("b1", "x", "B"),
        ("b2", "x", "B"),
    ]
    corpus = Corpus([Document(id=i, text=t, metadata={"author": a}) for i, t, a in docs])
    noisy = {"zulu": 0.6000000000000001, "alpha": 0.6, "x": -1.0}
    monkeypatch.setattr(ZetaClassic, "_score", lambda self, *args: noisy)
    table = ZetaClassic(group_by="author").fit_transform(corpus).tables[0]
    assert list(table["word"]) == ["alpha", "zulu"]


def test_cross_validation_keeps_probabilities_with_class_weights() -> None:
    from bitig.features import FeatureMatrix

    rng = np.random.default_rng(0)
    y = np.array(["a", "b"] * 10)
    fm = FeatureMatrix(rng.normal(size=(20, 3)), [str(i) for i in range(20)], list("xyz"), "mfw")
    clf = build_classifier("logreg", class_weight={"a": 1, "b": 3})
    assert cross_validate_bitig(clf, fm, y)["proba"].shape == (20, 2)


def test_missing_stanza_backend_gives_the_install_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    def missing(name: str) -> str:
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setitem(sys.modules, "spacy_stanza", None)
    monkeypatch.setattr(metadata, "version", missing)
    with pytest.raises(ImportError, match=r"bitig\[turkish\]"):
        SpacyPipeline(language="tr", cache_dir=tmp_path).parse(_DOCS)


def test_bayesian_case_lists_candidates_per_document(tmp_path: Path) -> None:
    from bitig.cases import _evidence_doc_id
    from bitig.report.scalars import load_latest_result, nearest_candidates

    case = _case(tmp_path, "bayesian")
    case.add_evidence(_MINI / "alice_two.txt", role="questioned")
    case.add_evidence(_MINI / "alice_one.txt", role="known", author="Alice")
    case.add_evidence(_MINI / "bob_one.txt", role="known", author="Bob")
    outcome = perform_run(case)
    assert outcome.status == "succeeded", outcome.message
    result = load_latest_result(case)
    assert result is not None
    ids = {_evidence_doc_id(e) for e in case.record.evidence.all_files()}
    assert {doc for doc, _ in nearest_candidates(result)} == ids
