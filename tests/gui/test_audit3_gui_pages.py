"""Behaviour of the GUI pages, driven through NiceGUI's simulated user (no browser)."""

from __future__ import annotations

import asyncio
import sys
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

pytest.importorskip("nicegui")
pytest.importorskip("webview")
pytest.importorskip("nicegui.testing.user_simulation")

from nicegui import ui
from nicegui.testing.user_interaction import UserInteraction
from nicegui.testing.user_simulation import user_simulation

import bitig.gui.app  # noqa: F401  (imports every page module)
from bitig.cases import Case
from bitig.config import load_config
from bitig.gui.pages import forensic, ingest, results, run, study
from bitig.gui.pages.case import evidence, findings, landing, method, report
from bitig.gui.pages.case import run as case_run
from bitig.gui.state import get_state, reset_state
from bitig.result import Result
from tests._signable import make_signable

_PAGES: dict[str, Callable[..., Any]] = {
    "/ingest": ingest.ingest_page,
    "/study": study.study_page,
    "/run": run.run_page,
    "/results": results.results_page,
    "/forensic": forensic.forensic_page,
    "/case": landing.case_landing_page,
    "/case/{case_id}/evidence": evidence.case_evidence_page,
    "/case/{case_id}/method": method.case_method_page,
    "/case/{case_id}/run": case_run.case_run_page,
    "/case/{case_id}/findings": findings.case_findings_page,
    "/case/{case_id}/report": report.case_report_page,
}


@asynccontextmanager
async def _simulation() -> AsyncIterator[Any]:
    # The simulation clears the page registry on entry and drops the page
    # modules (and `bitig` itself) from sys.modules on exit: register the pages
    # again, and put the modules back so other tests keep the same classes.
    modules = {k: v for k, v in sys.modules.items() if k.split(".")[0] == "bitig"}
    try:
        async with user_simulation() as user:
            for path, func in _PAGES.items():
                ui.page(path)(func)
            yield user
    finally:
        sys.modules.update(modules)


def _drive(scenario: Callable[[Any], Awaitable[None]]) -> None:
    async def main() -> None:
        async with _simulation() as user:
            await scenario(user)

    asyncio.run(main())


@pytest.fixture(autouse=True)
def _fresh_state(tmp_path: Path) -> Iterator[None]:
    reset_state()
    get_state().cases_dir = tmp_path / "cases"
    yield
    reset_state()


def _one(user: Any, kind: type, text: str) -> Any:
    """The single visible element of ``kind`` whose text or label contains ``text``."""
    (element,) = user.find(kind=kind, content=text).elements
    return element


def _click(user: Any, text: str) -> None:
    user.find(kind=ui.button, content=text).click()


def _texts(user: Any) -> str:
    """Text of every visible label and markdown element, one per line."""
    out = []
    for kind in (ui.label, ui.markdown):
        try:
            elements = user.find(kind).elements
        except AssertionError:
            continue
        out += [str(getattr(e, "text", None) or getattr(e, "content", "")) for e in elements]
    return "\n".join(out)


def _tables(user: Any) -> list[list[dict[str, Any]]]:
    try:
        return [t.rows for t in user.find(ui.table).elements]
    except AssertionError:
        return []


async def _until(condition: Callable[[], bool], seconds: float = 20.0) -> None:
    for _ in range(int(seconds / 0.02)):
        if condition():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition not reached in time")


def _case(tmp_path: Path, recipe: str = "imposters_lr", **kwargs: str) -> Case:
    return Case.create(
        tmp_path / "cases",
        id=kwargs.get("id", "c1"),
        title="Title",
        examiner="Examiner",
        recipe=recipe,
    )


def _text_file(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.write_text(f"some words written for {name}", encoding="utf-8")
    return path


def _with_run(case: Case, tmp_path: Path, result: Result) -> Case:
    case.add_evidence(_text_file(tmp_path, "k.txt"), role="known", author="Alice")
    case.regenerate_study_yaml()
    case.save()
    run_id = "2026-01-01T00-00-00Z"
    (case.runs_dir / run_id / "verify").mkdir(parents=True)
    result.to_json(case.runs_dir / run_id / "verify" / "result.json")
    case.register_run(run_id, case_state_hash=case._case_state_hash())
    return case


def _corpus(root: Path, name: str, *, metadata: bool = True) -> Path:
    folder = root / name
    folder.mkdir()
    rows = ["filename\tauthor"]
    for i in range(2):
        (folder / f"{name}_{i}.txt").write_text("a few plain words here", encoding="utf-8")
        rows.append(f"{name}_{i}.txt\tA{i}")
    if metadata:
        (folder / "metadata.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return folder


# ---------------------------------------------------------------------------
# Ingest
# ---------------------------------------------------------------------------


def test_second_corpus_replaces_the_detected_metadata(tmp_path: Path) -> None:
    one, two, three = (
        _corpus(tmp_path, "one"),
        _corpus(tmp_path, "two"),
        _corpus(tmp_path, "three", metadata=False),
    )

    async def scenario(user: Any) -> None:
        state = get_state()
        state.corpus_path, state.metadata_path = one, one / "metadata.tsv"
        await user.open("/ingest")
        corpus = _one(user, ui.input, "Corpus directory")
        metadata = _one(user, ui.input, "Metadata TSV")
        with user:
            corpus.value = str(two)
        assert metadata.value == str(two / "metadata.tsv")
        _click(user, "Load corpus")
        await _until(lambda: "**loaded:** 2 documents" in _texts(user))
        assert state.metadata_path == two / "metadata.tsv"
        with user:
            corpus.value = str(three)
        assert metadata.value == ""

    _drive(scenario)


def test_typed_metadata_path_survives_a_corpus_change(tmp_path: Path) -> None:
    two = _corpus(tmp_path, "two")

    async def scenario(user: Any) -> None:
        await user.open("/ingest")
        with user:
            _one(user, ui.input, "Metadata TSV").value = "/typed/by/hand.tsv"
            _one(user, ui.input, "Corpus directory").value = str(two)
        assert _one(user, ui.input, "Metadata TSV").value == "/typed/by/hand.tsv"

    _drive(scenario)


def test_csv_metadata_is_not_auto_selected(tmp_path: Path) -> None:
    folder = _corpus(tmp_path, "one", metadata=False)
    (folder / "metadata.csv").write_text("filename,author\n", encoding="utf-8")
    assert ingest._detect_metadata(folder) is None


def test_ingest_error_keeps_underscores_and_loads_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = _corpus(tmp_path, "alice_one")
    threads = []

    def failing_load(*args: Any, **kwargs: Any) -> None:
        threads.append(threading.current_thread())
        raise ValueError("bad file 'alice_one.txt', 'alice_two.txt'")

    monkeypatch.setattr(ingest, "load_corpus", failing_load)

    async def scenario(user: Any) -> None:
        await user.open("/ingest")
        assert "``filename``" in _texts(user)
        with user:
            _one(user, ui.input, "Corpus directory").value = str(folder)
        _click(user, "Load corpus")
        await _until(lambda: "**error:**" in _texts(user))
        assert "`ValueError: bad file 'alice_one.txt', 'alice_two.txt'`" in _texts(user)
        assert _one(user, ui.button, "Load corpus").enabled

    _drive(scenario)
    assert threads and threads[0] is not threading.main_thread()


# ---------------------------------------------------------------------------
# Study
# ---------------------------------------------------------------------------


def _saved_study(user: Any, path: Path) -> dict[str, Any]:
    with user:
        _one(user, ui.input, "Save study.yaml to").value = str(path)
    _click(user, "Save study.yaml")
    assert "**saved:**" in _texts(user), _texts(user)
    load_config(path)  # the study must be valid
    loaded: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return loaded


def _load_state(folder: Path) -> None:
    state = get_state()
    state.corpus_path, state.metadata_path = folder, folder / "metadata.tsv"
    state.corpus_doc_count, state.corpus_metadata_cols = 2, ["author"]


def test_cleared_number_field_is_reported(tmp_path: Path) -> None:
    _load_state(_corpus(tmp_path, "one"))

    async def scenario(user: Any) -> None:
        await user.open("/study")
        with user:
            _one(user, ui.number, "MFW n").value = None
        _click(user, "Save study.yaml")
        assert "**error:** MFW n is required" in _texts(user)

    _drive(scenario)


def test_study_writes_the_corpus_it_shows(tmp_path: Path) -> None:
    one, two = _corpus(tmp_path, "one"), _corpus(tmp_path, "two")
    _load_state(one)

    async def scenario(user: Any) -> None:
        await user.open("/study")
        _load_state(two)  # another tab loads a second corpus
        get_state().language = "tr"
        saved = _saved_study(user, tmp_path / "study.yaml")
        assert saved["corpus"] == {"path": str(one), "metadata": str(one / "metadata.tsv")}
        assert saved["preprocess"]["language"] == "en"

    _drive(scenario)


@pytest.mark.parametrize("kind", ["zeta", "consensus"])
def test_methods_without_a_feature_write_none(tmp_path: Path, kind: str) -> None:
    _load_state(_corpus(tmp_path, "one"))

    async def scenario(user: Any) -> None:
        await user.open("/study")
        feature = _one(user, ui.select, "Feature")
        with user:
            feature.value = "readability"
            _one(user, ui.number, "MFW n").value = None  # irrelevant here
            _one(user, ui.select, "Method").value = kind
        assert not feature.visible
        saved = _saved_study(user, tmp_path / "study.yaml")
        assert saved["features"] == []
        assert "features" not in saved["methods"][0]
        with user:
            _one(user, ui.select, "Method").value = "delta"
        assert feature.visible

    _drive(scenario)


def test_tsne_has_a_perplexity_field(tmp_path: Path) -> None:
    _load_state(_corpus(tmp_path, "one"))

    async def scenario(user: Any) -> None:
        await user.open("/study")
        with user:
            _one(user, ui.select, "Method").value = "reduce"
        saved = _saved_study(user, tmp_path / "pca.yaml")
        assert saved["methods"][0]["params"] == {"variant": "pca", "n_components": 2}
        with pytest.raises(AssertionError):
            _one(user, ui.number, "perplexity")

        with user:
            _one(user, ui.select, "Variant").value = "tsne"
        assert _one(user, ui.number, "perplexity").value == 30
        with user:
            _one(user, ui.number, "perplexity").value = 5
        saved = _saved_study(user, tmp_path / "tsne.yaml")
        assert saved["methods"][0]["params"]["perplexity"] == 5

    _drive(scenario)


# ---------------------------------------------------------------------------
# Run + Results
# ---------------------------------------------------------------------------


def _write_method(run_dir: Path, name: str, *, ok: bool) -> None:
    folder = run_dir / name
    folder.mkdir(parents=True)
    if ok:
        Result(method_name="m", values={"x": 1}).to_json(folder / "result.json")
    else:
        (folder / "error.txt").write_text(
            "Traceback\nValueError: n_splits=5 is too many\n", encoding="utf-8"
        )


def test_run_page_reports_failed_methods_and_blocks_a_second_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    calls = []

    def fake_run(_path: Path) -> Path:
        calls.append(1)
        release.wait(20)
        _write_method(tmp_path / "runs" / "r1", "classify_1", ok=False)
        _write_method(tmp_path / "runs" / "r1", "delta_1", ok=True)
        return Path("runs/r1")

    monkeypatch.setattr(run, "run_study", fake_run)
    monkeypatch.chdir(tmp_path)
    get_state().study_path = tmp_path / "study.yaml"

    async def scenario(user: Any) -> None:
        await user.open("/run")
        button = _one(user, ui.button, "Run study")
        _click(user, "Run study")
        await asyncio.sleep(0.05)  # the handler starts on the next loop turn
        assert not button.enabled
        _click(user, "Run study")
        release.set()
        await _until(lambda: button.enabled)
        run_dir = tmp_path / "runs" / "r1"
        assert "**failed:** 1 of 2 methods failed" in _texts(user)
        assert "**done.**" not in _texts(user)
        assert f"`{run_dir}`" in _texts(user)
        log = _one(user, ui.textarea, "Run log").value
        assert "[error] classify_1: ValueError: n_splits=5 is too many" in log
        assert get_state().run_dir == run_dir

        await user.open("/results")
        assert "classify_1: failed: ValueError: n_splits=5 is too many" in _texts(user)

    try:
        _drive(scenario)
    finally:
        release.set()
    assert len(calls) == 1


def test_run_page_still_says_done_when_all_methods_succeed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_method(tmp_path / "r1", "delta_1", ok=True)
    monkeypatch.setattr(run, "run_study", lambda _p: tmp_path / "r1")
    get_state().study_path = tmp_path / "study.yaml"

    async def scenario(user: Any) -> None:
        await user.open("/run")
        _click(user, "Run study")
        await _until(lambda: "**done.**" in _texts(user))

    _drive(scenario)


def _results_page(result: Result, tmp_path: Path, check: Callable[[Any], None]) -> None:
    (tmp_path / "run" / "method_1").mkdir(parents=True)
    result.to_json(tmp_path / "run" / "method_1" / "result.json")
    get_state().run_dir = tmp_path / "run"

    async def scenario(user: Any) -> None:
        await user.open("/results")
        check(user)

    _drive(scenario)


def test_interactive_results_page_renders(tmp_path: Path) -> None:
    pytest.importorskip("plotly")
    get_state().plot_format = "interactive"
    result = Result(
        method_name="pca",
        values={
            "coordinates": np.array([[1.0, 0.5], [-0.5, 1.2]]),
            "document_ids": ["a", "b"],
        },
    )
    _results_page(result, tmp_path, lambda user: user.find(ui.plotly))


@pytest.mark.parametrize(
    ("key", "values", "expected"),
    [("labels", np.array([1, -1]), "-1"), ("predictions", np.array(["A", "B"], object), "B")],
)
def test_results_pair_documents_with_labels(
    tmp_path: Path, key: str, values: np.ndarray, expected: str
) -> None:
    result = Result(
        method_name="kmeans",
        params={"n_clusters": 2},
        values={key: values, "document_ids": ["doc_a", "doc_b"]},
    )

    def check(user: Any) -> None:
        assert [{"document": "doc_a", "value": str(values[0])}, {"document": "doc_b", "value": expected}] in _tables(user)  # fmt: skip
        # json_editor hands only this dict to the browser-side editor.
        (editor,) = user.find(ui.json_editor).elements
        assert editor.props["properties"]["readOnly"] is True
        assert editor.props["properties"]["mode"] == "text"

    _results_page(result, tmp_path, check)


def test_results_show_attributions_as_uncalibrated(tmp_path: Path) -> None:
    result = Result(method_name="delta_burrows", values={"attributions": {"letter": "Alice"}})

    def check(user: Any) -> None:
        assert [{"document": "letter", "value": "Alice"}] in _tables(user)
        assert "uncalibrated" in _texts(user)

    _results_page(result, tmp_path, check)


def test_saved_bayesian_result_gives_a_posterior_figure(tmp_path: Path) -> None:
    pytest.importorskip("plotly")
    Result(
        method_name="bayesian_authorship",
        values={
            "proba": np.array([[0.7, 0.3], [0.2, 0.8]]),
            "classes": np.array(["alice", "bob"], dtype=object),
            "document_ids": ["d1", "d2"],
        },
    ).to_json(tmp_path / "result.json")
    loaded = Result.from_json(tmp_path / "result.json")
    assert isinstance(loaded.values["classes"], np.ndarray)
    assert [t for t, _ in results._plotly_figures_for(loaded)] == ["posterior"]


# ---------------------------------------------------------------------------
# Forensic
# ---------------------------------------------------------------------------


def _forensic_inputs(user: Any, tmp_path: Path) -> None:
    with user:
        _one(user, ui.input, "Known-author corpus").value = str(tmp_path / "known")
        _one(user, ui.input, "Questioned document").value = str(tmp_path / "q_doc.txt")
        _one(user, ui.input, "Impostor pool").value = str(tmp_path / "pool")


_UNMASKING_VALUES = {
    "accuracy_mean": 0.822,
    "accuracy_curve": [1.0, 0.966, 0.5],
    "accuracy_drop": 0.5,
    "curve_sd_over_resamples": [0.0, 0.031, 0.02],
    "n_rounds_measured": 2,
    "n_q_words": 2000,
    "n_k_words": 9000,
    "n_q_chunks": 4,
    "n_k_chunks": 18,
    "n_chunks_used_per_side": 4,
    "elimination_counts": [{"the": 9}, {"of": 7}],
    "warnings": [],
}


def test_unmasking_shows_the_curve_and_uses_the_chosen_language(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _corpus(tmp_path, "known", metadata=False)
    _text_file(tmp_path, "q_doc.txt")
    seen, release = [], threading.Event()

    def fake_verify(self: Any, *, questioned: str, known: Any, extractor: Any) -> Result:
        seen.append(known.language)
        release.wait(20)
        return Result(method_name="unmasking", values=_UNMASKING_VALUES)

    monkeypatch.setattr(forensic.Unmasking, "verify", fake_verify)
    get_state().language = "de"

    async def scenario(user: Any) -> None:
        await user.open("/forensic")
        assert _one(user, ui.select, "Language").value == "de"
        _forensic_inputs(user, tmp_path)
        with user:
            _one(user, ui.select, "Language").value = "tr"
        _click(user, "Verify")
        await asyncio.sleep(0.05)  # the handler starts on the next loop turn
        assert not _one(user, ui.button, "Verify").enabled
        release.set()
        await _until(lambda: _one(user, ui.button, "Verify").enabled)
        text = _texts(user)
        assert "`1.00, 0.97, 0.50`" in text
        assert "**`n_q_chunks`**: `4`" in text
        assert "(`accuracy_mean`)**: `0.822` (low = more same-author-like)" in text
        assert "not a verdict; compare it with known pairs of similar genre and length" in text
        assert "draws**: `0.031`" in text

        with user:
            _one(user, ui.number, "chunk_size").value = None
        _click(user, "Verify")
        await _until(lambda: "**failed:**" in _texts(user))
        assert "chunk_size is required" in _texts(user)
        assert _one(user, ui.button, "Verify").enabled

    try:
        _drive(scenario)
    finally:
        release.set()
    assert seen == ["tr"]
    assert get_state().language == "de"


def test_impostors_page_gives_the_same_result_as_the_api(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bitig.corpus import Corpus, Document
    from bitig.features import CharNgramExtractor
    from bitig.forensic import GeneralImpostors
    from bitig.io import load_corpus

    known_dir = _corpus(tmp_path, "known", metadata=False)
    for path in known_dir.glob("*.txt"):
        path.write_text("a few plain words here and four more words", encoding="utf-8")
    _corpus(tmp_path, "pool", metadata=False)
    q_file = _text_file(tmp_path, "q_doc.txt")

    threads = []
    fit = CharNgramExtractor.fit

    def spied_fit(self: Any, corpus: Corpus) -> Any:
        threads.append(threading.current_thread())
        return fit(self, corpus)

    monkeypatch.setattr(CharNgramExtractor, "fit", spied_fit)

    known, pool = load_corpus(tmp_path / "known"), load_corpus(tmp_path / "pool")
    questioned = Corpus(documents=[Document(id="q_doc", text=q_file.read_text())])
    extractor = CharNgramExtractor(n=3, scale="zscore")
    extractor.fit(Corpus(documents=[*known.documents, *pool.documents, *questioned.documents]))
    expected = GeneralImpostors(n_iterations=100, seed=42).verify(
        questioned=extractor.transform(questioned),
        known=extractor.transform(known),
        impostors=extractor.transform(pool),
    )
    threads.clear()

    async def scenario(user: Any) -> None:
        await user.open("/forensic")
        _forensic_inputs(user, tmp_path)
        with user:
            _one(user, ui.select, "Method").value = "impostors"
        _click(user, "Verify")
        await _until(lambda: "**done.**" in _texts(user) or "**failed" in _texts(user))
        for key, value in expected.values.items():
            if isinstance(value, float):
                assert f"**`{key}`**: `{value}`" in _texts(user)
        assert "known texts 9 words, impostor texts 5 words" in _texts(user)
        assert "only when these two lengths are about equal" in _texts(user)
        assert "Longer known texts shift the score" in _texts(user)

    _drive(scenario)
    assert threads and threads[0] is not threading.main_thread()


# ---------------------------------------------------------------------------
# Case pages
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("content", ["{", "{}", "[]"])
def test_damaged_case_json_is_reported_as_not_found(tmp_path: Path, content: str) -> None:
    _case(tmp_path).case_json_path.write_text(content, encoding="utf-8")

    async def scenario(user: Any) -> None:
        await user.open("/case/c1/evidence")
        assert "Case not found: c1" in _texts(user)

    _drive(scenario)


def test_new_case_needs_title_and_examiner(tmp_path: Path) -> None:
    async def scenario(user: Any) -> None:
        await user.open("/case")
        _click(user, "New case")
        with user:
            _one(user, ui.input, "Case id").value = "c1"
            _one(user, ui.input, "Title").value = "T"
            _one(user, ui.input, "Examiner").value = "  "
        _click(user, "Create")
        assert "Title and examiner are required." in _texts(user)
        assert not (tmp_path / "cases" / "c1").exists()

    _drive(scenario)


def test_evidence_step_updates_navigation_and_banners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _case(tmp_path)

    async def pick(*_args: Any, **_kwargs: Any) -> str:
        return str(_text_file(tmp_path, "q.txt"))

    monkeypatch.setattr(evidence, "pick_file", pick)
    monkeypatch.setattr(evidence, "is_native_available", lambda: True)

    async def scenario(user: Any) -> None:
        await user.open("/case/c1/evidence")
        assert not _one(user, ui.button, "Next: Method").enabled
        user.find(kind=ui.button, content="+ Add file").click()  # lowest id: Questioned
        await _until(lambda: "1 file(s)" in _texts(user))
        assert _one(user, ui.button, "Next: Method").enabled

        (case.root / "evidence" / "questioned" / "q.txt").write_text("changed", encoding="utf-8")
        await user.open("/case/c1/evidence")
        assert "Chain-of-custody mismatch" in _texts(user)
        assert not _one(user, ui.button, "Next: Method").enabled
        _click(user, "Re-acknowledge…")
        with user:
            _one(user, ui.textarea, "Reason").value = "re-export"
        (confirm,) = (b for b in user.find(kind=ui.button).elements if b.text == "Re-acknowledge")
        UserInteraction(user, {confirm}, None).click()
        assert "Chain-of-custody mismatch" not in _texts(user)
        assert _one(user, ui.button, "Next: Method").enabled

    _drive(scenario)


def test_evidence_step_lists_unregistered_files(tmp_path: Path) -> None:
    case = _case(tmp_path)
    case.evidence_role_dir("known").mkdir(parents=True, exist_ok=True)
    (case.evidence_role_dir("known") / "stray.txt").write_text("x", encoding="utf-8")

    async def scenario(user: Any) -> None:
        await user.open("/case/c1/evidence")
        assert "evidence/known/stray.txt" in _texts(user)

    _drive(scenario)


def _open_tile(user: Any, recipe_id: str) -> None:
    """Click the recipe tile that carries ``id=<recipe_id>``."""
    (label,) = (e for e in user.find(ui.label).elements if e.text == f"id={recipe_id}")
    UserInteraction(user, {label.parent_slot.parent}, None).click()


def test_recipe_tile_changes_the_case_on_save_only(tmp_path: Path) -> None:
    case = _case(tmp_path)
    case.set_param("methods[verify].candidate", "Alice")
    before = case.case_json_path.read_bytes()

    async def scenario(user: Any) -> None:
        await user.open("/case/c1/method")
        _open_tile(user, "delta_attribution")
        assert "Save switches this case from imposters_lr to delta_attribution" in _texts(user)
        _click(user, "Cancel")
        assert case.case_json_path.read_bytes() == before

        await user.open("/case/c1/method")
        _open_tile(user, "delta_attribution")
        _click(user, "Save")
        await asyncio.sleep(0)
        record = Case.load(case.root).record
        assert (record.recipe, record.mode) == ("delta_attribution", "research")

    _drive(scenario)


def test_invalid_drawer_value_leaves_the_recipe_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bitig.gui.widgets import recipe_drawer

    case = _case(tmp_path)
    before = case.case_json_path.read_bytes()
    monkeypatch.setattr(
        recipe_drawer, "_read_widget_value", lambda f, _w: "x" if f.target == "seed" else f.default
    )

    async def scenario(user: Any) -> None:
        await user.open("/case/c1/method")
        _open_tile(user, "delta_attribution")
        _click(user, "Save")
        assert "failed at" in _texts(user)
        assert case.case_json_path.read_bytes() == before

    _drive(scenario)


def test_too_small_drawer_value_leaves_the_recipe_alone(tmp_path: Path) -> None:
    case = _case(tmp_path)
    before = case.case_json_path.read_bytes()

    async def scenario(user: Any) -> None:
        await user.open("/case/c1/method")
        _open_tile(user, "delta_attribution")
        size = next(e for e in user.find(ui.number).elements if e.props["label"] == "MFW size")
        with user:
            size.value = -5
        _click(user, "Save")
        assert "MFW size: must be at least 1" in _texts(user)
        assert case.case_json_path.read_bytes() == before

    _drive(scenario)


def test_findings_list_bayesian_candidates(tmp_path: Path) -> None:
    result = Result(
        method_name="bayesian_authorship",
        values={"document_ids": ["letter"], "predictions": np.array(["Alice"])},
    )
    _with_run(_case(tmp_path, "bayesian"), tmp_path, result)

    async def scenario(user: Any) -> None:
        await user.open("/case/c1/findings")
        assert [{"document": "letter", "role": "—", "nearest": "Alice"}] in _tables(user)

    _drive(scenario)


def test_rejected_custom_study_is_explained_and_does_not_reset_the_recipe(tmp_path: Path) -> None:
    case = _case(tmp_path)
    case.set_param("methods[verify].candidate", "Alice")
    before = case.case_json_path.read_bytes()

    async def scenario(user: Any) -> None:
        await user.open("/case/c1/method")
        _open_tile(user, "custom")
        for text in ("methods: 5", "methods: [5]", "features: {a: 1}"):
            (editor,) = user.find(ui.codemirror).elements
            with user:
                editor.value = text
            _click(user, "Save")
            assert "must be a list of mappings" in _texts(user)
        with user:
            editor.value = "seed: not-a-number"
        _click(user, "Save")
        assert "seed" in _texts(user)
        _click(user, "Cancel")
        assert case.case_json_path.read_bytes() == before

        _open_tile(user, "imposters_lr")
        assert "Save switches this case" not in _texts(user)
        assert _one(user, ui.input, "andidate").value == "Alice"

    _drive(scenario)


def test_leaving_the_case_run_page_is_not_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    case = make_signable(_case(tmp_path, "exploration"))
    release, finished = threading.Event(), threading.Event()

    def slow_run(_case: Case) -> Any:
        release.wait(20)
        finished.set()
        raise RuntimeError("analysis broke")

    monkeypatch.setattr(case_run, "perform_run", slow_run)

    async def scenario(user: Any) -> None:
        client = await user.open(f"/case/{case.record.id}/run")
        _click(user, "Run analysis")
        await asyncio.sleep(0.05)
        client.delete()
        release.set()
        await _until(finished.is_set)
        await _until(lambda: "analysis broke" in caplog.text)

    try:
        _drive(scenario)
    finally:
        release.set()
    assert "has been deleted" not in caplog.text
    assert "failed after its page was closed" in caplog.text


def test_successful_case_run_after_leaving_the_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from types import SimpleNamespace

    case = make_signable(_case(tmp_path, "exploration"))
    release = threading.Event()

    def slow_run(_case: Case) -> Any:
        release.wait(20)
        return SimpleNamespace(methods=[], message="ok", status="success", unlocks_findings=True)

    monkeypatch.setattr(case_run, "perform_run", slow_run)

    async def scenario(user: Any) -> None:
        client = await user.open(f"/case/{case.record.id}/run")
        _click(user, "Run analysis")
        await asyncio.sleep(0.05)
        client.delete()
        release.set()
        await asyncio.sleep(0.5)

    try:
        _drive(scenario)
    finally:
        release.set()
    assert "has been deleted" not in caplog.text


def test_findings_state_label_follows_the_case(tmp_path: Path) -> None:
    case = _case(tmp_path, "delta_attribution")
    outdated = "from an earlier state of this case"

    async def scenario(user: Any) -> None:
        await user.open("/case/c1/findings")
        assert "no run yet" in _texts(user)
        assert "●" not in _texts(user)

        _with_run(
            case,
            tmp_path,
            Result(method_name="delta_burrows", values={"attributions": {"letter": "Alice"}}),
        )
        await user.open("/case/c1/findings")
        assert "● matches current case settings" in _texts(user)
        assert outdated not in _texts(user)
        assert [{"document": "letter", "role": "—", "nearest": "Alice"}] in _tables(user)
        assert "uncalibrated" in _texts(user)
        await user.open("/case/c1/report")
        assert outdated not in _texts(user)

        case.change_recipe("exploration")
        await user.open("/case/c1/findings")
        assert "● case changed since this run; re-run" in _texts(user)
        assert outdated in _texts(user)
        await user.open("/case/c1/report")
        assert outdated in _texts(user)

    _drive(scenario)


def test_findings_for_a_signed_case(tmp_path: Path) -> None:
    case = make_signable(_case(tmp_path, "exploration"))
    case.mark_signed()

    async def scenario(user: Any) -> None:
        await user.open("/case/c1/findings")
        assert "● matches current case settings" in _texts(user)

        # A case signed before the run's state was recorded: nothing to compare.
        case.record.latest_run_state_hash = None
        case.save()
        await user.open("/case/c1/findings")
        assert "● case changed" not in _texts(user)
        assert "from an earlier state" not in _texts(user)

    _drive(scenario)


def test_findings_list_gi_scores_for_several_documents(tmp_path: Path) -> None:
    _with_run(
        _case(tmp_path),
        tmp_path,
        Result(method_name="general_imposters_cosine", values={"scores": {"q1": 0.5, "q2": 0.25}}),
    )

    async def scenario(user: Any) -> None:
        await user.open("/case/c1/findings")
        assert [{"document": "q1", "score": "0.5"}, {"document": "q2", "score": "0.25"}] in _tables(user)  # fmt: skip

    _drive(scenario)


@pytest.mark.parametrize("recipe", ["imposters_lr", "delta_attribution"])
def test_report_step_shows_custody_history(tmp_path: Path, recipe: str) -> None:
    case = _case(tmp_path, recipe)
    case.add_evidence(_text_file(tmp_path, "k.txt"), role="known", author="A")
    (case.root / "evidence" / "known" / "k.txt").write_text("other bytes", encoding="utf-8")
    case.reacknowledge_evidence("evidence/known/k.txt", reason="OCR re-export", by="B")
    case.set_control_corpus("POOL", n_docs=3)
    case.record.forked_from = {"case_id": "parent-case", "at": "2026-01-01"}
    case.save()

    async def scenario(user: Any) -> None:
        await user.open("/case/c1/report")
        text = _texts(user)
        assert "Forked from case 'parent-case'" in text
        assert "OCR re-export" in text
        assert "report-renderer split" not in text
        if case.record.mode == "forensic":
            assert "control: POOL (n_docs=3; not used by the analysis)" in text

    _drive(scenario)


def test_pdf_export_runs_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    make_signable(_case(tmp_path, "exploration"))
    release, threads = threading.Event(), []

    def fake_export(_case: Case, *, format: str) -> Path:
        threads.append(threading.current_thread())
        release.wait(20)
        return tmp_path / "out.pdf"

    monkeypatch.setattr(report, "build_case_report", fake_export)

    async def scenario(user: Any) -> None:
        await user.open("/case/c1/report")
        _click(user, "Export PDF")
        await asyncio.sleep(0.05)  # the handler starts on the next loop turn
        assert not _one(user, ui.button, "Export PDF").enabled
        assert not _one(user, ui.button, "Sign & lock").enabled
        release.set()
        await _until(lambda: _one(user, ui.button, "Export PDF").enabled)
        assert _one(user, ui.button, "Sign & lock").enabled
        assert any("out.pdf" in m for m in user.notify.messages)

    try:
        _drive(scenario)
    finally:
        release.set()
    assert threads[0] is not threading.main_thread()
