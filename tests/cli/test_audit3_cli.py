"""CLI behaviour on user mistakes, unusual labels and empty results."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import bitig.cli as cli
from bitig.cli import app

runner = CliRunner()

_TEXTS = {
    "a1": ("Ann", "train", "the cat sat upon the mat and the dog ran to the old house"),
    "a2": ("Ann", "train", "the cat ran upon the hill and the dog sat by the old house"),
    "a3": ("Ann", "test", "the cat slept upon the mat and the dog ran to the old barn"),
    "b1": ("Bob", "train", "a ship sailed on by night while a storm rose on a dark sea"),
    "b2": ("Bob", "train", "a ship turned on by night while a wind rose on a dark sea"),
    "b3": ("Bob", "test", "a ship sailed on by day while a storm fell on a dark sea"),
}


def _write_corpus(root: Path, authors: dict[str, str] | None = None) -> Path:
    root.mkdir()
    rows = ["filename\tauthor\trole"]
    for name, (author, role, text) in _TEXTS.items():
        (root / f"{name}.txt").write_text(text, encoding="utf-8")
        rows.append(f"{name}.txt\t{(authors or {}).get(author, author)}\t{role}")
    (root / "metadata.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return root


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.delenv("BITIG_DEBUG", raising=False)
    return _write_corpus(tmp_path / "corpus")


def _run(command: str, corpus: Path, *args: str, meta: bool = True) -> tuple[int, str]:
    metadata = ["-m", str(corpus / "metadata.tsv")] if meta else []
    result = runner.invoke(app, [command, str(corpus), *metadata, *args])
    # A handled mistake ends in SystemExit; anything else would be a traceback for the user.
    assert result.exception is None or isinstance(result.exception, SystemExit), result.exception
    return result.exit_code, " ".join(result.output.split())


def _blank_author(corpus: Path, name: str) -> None:
    path = corpus / "metadata.tsv"
    text = re.sub(rf"^{name}\.txt\t\w+", f"{name}.txt\t", path.read_text("utf-8"), flags=re.M)
    path.write_text(text, encoding="utf-8")


# --- empty feature matrices -------------------------------------------------------------


def test_delta_refuses_to_attribute_without_features(corpus: Path) -> None:
    code, out = _run("delta", corpus, "--mfw-min", "99")
    assert code == 1
    assert "no features left" in out
    assert "6 document(s)" in out
    assert "99" in out


def test_bayesian_and_features_refuse_an_empty_matrix(corpus: Path) -> None:
    # One training document cannot reach the minimum document frequency of 2.
    path = corpus / "metadata.tsv"
    path.write_text(
        "filename\tauthor\trole\n"
        + "".join(f"{n}.txt\tAnn\t{'train' if n == 'a1' else 'test'}\n" for n in _TEXTS),
        encoding="utf-8",
    )
    code, out = _run("bayesian", corpus, "--test-filter", "role=test")
    assert code == 1
    assert "no features left" in out

    code, out = _run("features", corpus, "--min-df", "100", "-o", "f.parquet")
    assert code == 1
    assert "no features left" in out
    assert not Path("f.parquet").exists()


@pytest.mark.parametrize(
    ("command", "option"),
    [
        ("delta", "--mfw"),
        ("delta", "--mfw-min"),
        ("bayesian", "--mfw"),
        ("classify", "--mfw"),
        ("features", "--n"),
        ("features", "--min-df"),
    ],
)
def test_counts_must_be_positive(corpus: Path, command: str, option: str) -> None:
    for value in ("0", "-5"):
        code, _ = _run(command, corpus, option, value)
        assert code == 2


# --- --test-filter and label columns ----------------------------------------------------


@pytest.mark.parametrize("command", ["delta", "bayesian"])
@pytest.mark.parametrize(
    ("test_filter", "message"),
    [
        ("bad", "must be 'key=value'"),
        ("=x", "must be 'key=value'"),
        ("", "must be 'key=value'"),
        ("role=nope", "matched no documents"),
        ("nokey=test", "matched no documents"),
    ],
)
def test_useless_test_filter_is_refused(
    corpus: Path, command: str, test_filter: str, message: str
) -> None:
    code, out = _run(command, corpus, "--test-filter", test_filter)
    assert code == 1
    assert message in out


@pytest.mark.parametrize("command", ["delta", "bayesian"])
def test_test_filter_must_leave_training_documents(corpus: Path, command: str) -> None:
    path = corpus / "metadata.tsv"
    path.write_text(path.read_text("utf-8").replace("train", "test"), encoding="utf-8")
    code, out = _run(command, corpus, "--test-filter", "role=test")
    assert code == 1
    assert "nothing left to train on" in out


@pytest.mark.parametrize("command", ["delta", "bayesian", "classify", "zeta"])
def test_missing_group_by_column_is_named(corpus: Path, command: str) -> None:
    code, out = _run(command, corpus, "--group-by", "nope")
    assert code == 1
    assert "no metadata column 'nope'; available: author, role" in out


def test_missing_groups_by_column_is_named(corpus: Path) -> None:
    code, out = _run("classify", corpus, "--cv-kind", "loao", "--groups-by", "nope")
    assert code == 1
    assert "no metadata column 'nope'" in out


@pytest.mark.parametrize("command", ["delta", "bayesian", "classify", "zeta"])
def test_partly_blank_group_by_column_lists_the_documents(corpus: Path, command: str) -> None:
    _blank_author(corpus, "a2")
    code, out = _run(command, corpus)
    assert code == 1
    assert "blank for 1 document(s): a2" in out


@pytest.mark.parametrize("command", ["delta", "bayesian"])
def test_held_out_documents_may_be_unlabelled(corpus: Path, command: str) -> None:
    _blank_author(corpus, "a3")
    code, out = _run(command, corpus, "--test-filter", "role=test")
    assert code == 0, out
    assert "<unknown>" in out


@pytest.mark.parametrize("command", ["delta", "bayesian"])
def test_in_sample_attributions_are_labelled(corpus: Path, command: str) -> None:
    code, out = _run(command, corpus)
    assert code == 0, out
    assert "in-sample" in out
    code, out = _run(command, corpus, "--test-filter", "role=test")
    assert code == 0, out
    assert "in-sample" not in out


# --- zeta -------------------------------------------------------------------------------


@pytest.mark.parametrize("option", ["--group-a", "--group-b"])
def test_zeta_needs_both_groups(corpus: Path, option: str) -> None:
    code, out = _run("zeta", corpus, option, "Ann")
    assert code == 1
    assert "must be given together" in out


def test_zeta_names_an_unknown_group(corpus: Path) -> None:
    code, out = _run("zeta", corpus, "--group-a", "Ann", "--group-b", "Nope")
    assert code == 1
    assert "author='Nope'" in out
    assert "known: Ann, Bob" in out


# --- one error line instead of a traceback ----------------------------------------------


@pytest.mark.parametrize(
    ("command", "args", "message"),
    [
        ("consensus", ["--bands", "100,abc"], "comma-separated integers"),
        ("consensus", ["--subsample", "3"], "subsample must be in"),
        ("classify", ["--estimator", "zz"], "unknown classifier 'zz'"),
        ("classify", ["--folds", "5"], "n_splits=5"),
        ("cluster", ["--linkage", "zz"], "Invalid method: zz"),
        ("reduce", ["--method", "tsne"], "perplexity"),
        ("reduce", ["--n-components", "50"], "n_components=50"),
        ("features", ["-o", "nodir/x.parquet"], "nodir"),
        ("ingest", ["-l", "xx"], "Unknown language code: 'xx'"),
    ],
)
def test_bad_values_print_one_error_line(
    corpus: Path, command: str, args: list[str], message: str
) -> None:
    code, out = _run(command, corpus, *args)
    assert code == 1
    assert "error:" in out
    assert message in out


def test_bad_corpora_print_one_error_line(corpus: Path, tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    code, out = _run("cluster", empty, meta=False)
    assert (code, "no files matching" in out) == (1, True)

    (corpus / "a1.txt").write_bytes(b"\xff\xfe\xff")
    code, out = _run("cluster", corpus)
    assert (code, "codec can't decode" in out) == (1, True)

    (corpus / "metadata.tsv").write_text("name\tauthor\nx\ty\n", encoding="utf-8")
    code, out = _run("cluster", corpus)
    assert (code, "'filename' column" in out) == (1, True)


def test_shell_reports_a_missing_metadata_file(corpus: Path) -> None:
    result = runner.invoke(app, ["shell", str(corpus), "-m", "nofile.tsv"])
    assert result.exit_code == 1
    assert "FileNotFoundError: nofile.tsv" in result.output


def test_plot_reports_a_corrupt_result(tmp_path: Path) -> None:
    (tmp_path / "result.json").write_text("{", encoding="utf-8")
    result = runner.invoke(app, ["plot", str(tmp_path)])
    assert result.exit_code == 1
    assert "not valid JSON" in " ".join(result.output.split())


def test_bitig_debug_keeps_the_traceback(corpus: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BITIG_DEBUG", "1")
    result = runner.invoke(app, ["consensus", str(corpus), "--subsample", "3"])
    assert isinstance(result.exception, ValueError)


def test_broken_pipe_is_not_reported_as_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.core import TyperGroup

    from bitig.cli._common import BitigGroup

    def _raise(self: object, ctx: object) -> None:
        raise BrokenPipeError

    monkeypatch.setattr(TyperGroup, "invoke", _raise)
    with pytest.raises(BrokenPipeError):
        BitigGroup(name="x").invoke(None)


# --- user text is printed as written ----------------------------------------------------


@pytest.mark.parametrize("command", ["delta", "bayesian", "classify", "zeta"])
def test_labels_with_markup_characters_are_shown(tmp_path: Path, command: str) -> None:
    corpus = _write_corpus(tmp_path / "corpus", {"Ann": "[anon]", "Bob": "[/b]x"})
    args = ["--folds", "2"] if command == "classify" else []
    code, out = _run(command, corpus, *args)
    assert code == 0, out
    assert "[anon]" in out
    assert "[/b]x" in out


def test_output_paths_with_markup_characters_are_shown(corpus: Path) -> None:
    code, out = _run("cluster", corpus, "-o", "c[red]x.parquet")
    assert code == 0, out
    assert "c[red]x.parquet" in out


def test_embed_without_the_extra_prints_the_install_hint(
    corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("bitig.features.embeddings._sentence_transformers_available", False)
    code, out = _run("embed", corpus)
    assert code == 1
    assert "error:" in out
    assert "bitig[embeddings]" in out


# --- features ---------------------------------------------------------------------------


def _features(corpus: Path, *args: str) -> pd.DataFrame:
    code, out = _run("features", corpus, "-o", "f.parquet", *args)
    assert code == 0, out
    return pd.read_parquet("f.parquet")


def test_ngram_order_defaults_to_the_extractor_default(corpus: Path) -> None:
    chars = _features(corpus, "--type", "char_ngram")
    assert {len(c) for c in chars.columns} == {3}
    pd.testing.assert_frame_equal(chars, _features(corpus, "--type", "char_ngram", "--n", "3"))
    words = _features(corpus, "--type", "word_ngram")
    assert not any(" " in c for c in words.columns)
    pd.testing.assert_frame_equal(
        _features(corpus, "--type", "mfw"), _features(corpus, "--type", "mfw", "--n", "1000")
    )


def test_scale_is_validated_and_applied(corpus: Path) -> None:
    code, out = _run("features", corpus, "--scale", "nope")
    assert code == 1
    assert "unknown scale 'nope'" in out

    code, out = _run("features", corpus, "--type", "punctuation", "--scale", "l1")
    assert code == 1
    assert "not available for --type punctuation" in out

    default = _features(corpus, "--type", "function_word")
    unscaled = _features(corpus, "--type", "function_word", "--scale", "none")
    pd.testing.assert_frame_equal(default, unscaled)
    l1 = _features(corpus, "--type", "function_word", "--scale", "l1")
    np.testing.assert_allclose(l1.to_numpy().sum(axis=1), 1.0)


# --- other commands ---------------------------------------------------------------------


@pytest.mark.parametrize("sub", ["size", "list", "clear"])
def test_cache_commands_do_not_create_the_cache(tmp_path: Path, sub: str) -> None:
    missing = tmp_path / "nonexist"
    result = runner.invoke(app, ["cache", sub, "--cache-dir", str(missing)])
    assert result.exit_code == 0
    assert "no cache at" in result.output
    assert not missing.exists()


def test_classify_prints_per_author_metrics(corpus: Path) -> None:
    code, out = _run("classify", corpus, "--folds", "3")
    assert code == 0, out
    assert "macro_f1" in out
    for column in ("precision", "recall", "f1", "support"):
        assert column in out
    assert re.search(r"Ann \S \d\.\d{3} \S \d\.\d{3} \S \d\.\d{3} \S 3\b", out), out
    assert re.search(r"Bob \S \d\.\d{3} \S \d\.\d{3} \S \d\.\d{3} \S 3\b", out), out


def test_reduce_is_reproducible(corpus: Path) -> None:
    frames = []
    for seed in ("42", "42", "7"):
        code, out = _run("reduce", corpus, "--method", "mds", "--seed", seed, "-o", "r.parquet")
        assert code == 0, out
        frames.append(pd.read_parquet("r.parquet"))
    pd.testing.assert_frame_equal(frames[0], frames[1])
    assert not np.allclose(frames[0], frames[2])


def test_reduce_default_seed(corpus: Path) -> None:
    code, _ = _run("reduce", corpus, "--method", "mds", "-o", "r.parquet")
    assert code == 0
    first = pd.read_parquet("r.parquet")
    _run("reduce", corpus, "--method", "mds", "-o", "r.parquet")
    pd.testing.assert_frame_equal(first, pd.read_parquet("r.parquet"))


class _StubPipe:
    kwargs: dict[str, object]
    error: Exception | None = None

    def __init__(self, **kwargs: object) -> None:
        type(self).kwargs = kwargs
        self.cache = type("C", (), {"keys": lambda self: [], "size_bytes": lambda self: 0})()

    def parse(self, corpus: object) -> None:
        if self.error is not None:
            raise self.error


def test_ingest_resolves_the_pipeline_from_the_language(
    corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.ingest_cmd, "SpacyPipeline", _StubPipe)
    assert _run("ingest", corpus, "-l", "tr")[0] == 0
    assert _StubPipe.kwargs["language"] == "tr"
    assert _StubPipe.kwargs["model"] is None
    assert _StubPipe.kwargs["backend"] is None

    # A named spaCy model must not be sent to Stanza, Turkish's default backend.
    assert _run("ingest", corpus, "-l", "tr", "--spacy-model", "tr_core_news_md")[0] == 0
    assert _StubPipe.kwargs["model"] == "tr_core_news_md"
    assert _StubPipe.kwargs["backend"] == "spacy"


def test_ingest_reports_a_missing_stanza_model(
    corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli.ingest_cmd, "SpacyPipeline", _StubPipe)
    monkeypatch.setattr(_StubPipe, "error", RuntimeError("Stanza model for 'tr' not found"))
    code, out = _run("ingest", corpus, "-l", "tr")
    assert code == 1
    assert "error: Stanza model for 'tr' not found" in out
