"""Regression tests for the attribution, clustering and contrast methods."""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import (
    LeaveOneGroupOut,
    LeaveOneOut,
    StratifiedKFold,
    cross_val_predict,
)

from bitig.corpus import Corpus, Document
from bitig.features import FeatureMatrix, MFWExtractor, WordNgramExtractor
from bitig.io import load_corpus
from bitig.methods.classify import FeatureTransformer, build_classifier, cross_validate_bitig
from bitig.methods.consensus import BootstrapConsensus, _build_newick, _zscored_mfw
from bitig.methods.delta import DELTA_VARIANTS, EderDelta
from bitig.methods.imposters import GeneralImposters
from bitig.methods.reduce import MDSReducer, UMAPReducer
from bitig.methods.rolling_delta import RollingDelta
from bitig.methods.zeta import ZetaClassic
from bitig.viz import plot_zeta

_FED = Path(__file__).parent.parent / "fixtures" / "federalist"


def _corpus(counts: dict[str, int], n_words: int = 60, seed: int = 0) -> Corpus:
    rng = np.random.default_rng(seed)
    words = ["the", "of", "and", "to", "in", "that", "upon", "while", "It", "ŞU"]
    return Corpus(
        documents=[
            Document(
                id=f"{author}{i}",
                text=" ".join(rng.choice(words, size=n_words)),
                metadata={"author": author},
            )
            for author, n in counts.items()
            for i in range(n)
        ]
    )


def _fm(X: np.ndarray, feature_type: str = "mfw") -> FeatureMatrix:  # noqa: N803
    return FeatureMatrix(
        X=X,
        document_ids=[f"d{i}" for i in range(X.shape[0])],
        feature_names=[f"f{j}" for j in range(X.shape[1])],
        feature_type=feature_type,
    )


# --- Zeta ---


def test_zeta_word_lists_do_not_depend_on_the_hash_seed() -> None:
    script = (
        "from bitig.io import load_corpus\n"
        "from bitig.methods.zeta import ZetaClassic\n"
        f"c = load_corpus({str(_FED)!r}, metadata={str(_FED / 'metadata.tsv')!r})\n"
        "r = ZetaClassic(group_by='author', top_k=20, group_a='Hamilton', "
        "group_b='Madison').fit_transform(c)\n"
        "print([list(t['word']) for t in r.tables])\n"
    )
    outputs = {
        subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONHASHSEED": seed},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in ("1", "2")
    }
    assert len(outputs) == 1


def test_zeta_breaks_ties_alphabetically() -> None:
    corpus = Corpus(
        documents=[
            Document(id="a", text="pear fig apple common", metadata={"g": "A"}),
            Document(id="b", text="plum date cherry common", metadata={"g": "B"}),
        ]
    )
    df_a, df_b = ZetaClassic(group_by="g", top_k=2).fit_transform(corpus).tables
    assert list(df_a["word"]) == ["apple", "fig"]
    assert list(df_b["word"]) == ["cherry", "date"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"group_a": "C"}, "both group_a and group_b"),
        ({"group_b": "C"}, "both group_a and group_b"),
        ({"group_a": "A", "group_b": "Z"}, r"unknown group.*'Z'.*\['A', 'B', 'C'\]"),
        ({"group_a": "A", "group_b": "A"}, "must differ"),
    ],
)
def test_zeta_rejects_unusable_group_choice(kwargs: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ZetaClassic(group_by="author", **kwargs).fit_transform(_corpus({"A": 2, "B": 2, "C": 2}))


def test_zeta_empty_tables_keep_their_columns() -> None:
    corpus = Corpus(
        documents=[
            Document(id="a", text="same words", metadata={"g": "A"}),
            Document(id="b", text="same words", metadata={"g": "B"}),
        ]
    )
    result = ZetaClassic(group_by="g").fit_transform(corpus)
    for table in result.tables:
        assert table.empty
        assert list(table.columns) == ["word", "zeta", "prop_a", "prop_b"]
    plot_zeta(*result.tables)


# --- General Imposters / Rolling Delta ---


def _imposters(corpus: Corpus, target_ids: list[str]):  # type: ignore[no-untyped-def]
    return GeneralImposters(
        target_ids=target_ids, candidate="A", group_by="author", n_iter=5, mfw_n=8
    ).fit_transform(corpus)


def test_unknown_target_ids_are_rejected() -> None:
    corpus = _corpus({"A": 3, "B": 3})
    with pytest.raises(ValueError, match=r"not found in the corpus: \['A1x'\]"):
        _imposters(corpus, ["A0", "A1x"])
    with pytest.raises(ValueError, match=r"not found in the corpus: \['A1x'\]"):
        RollingDelta(
            target_ids=["A0", "A1x"], group_by="author", window_size=20, mfw_n=8
        ).fit_transform(corpus)


def test_imposters_reports_unequal_document_counts() -> None:
    with pytest.warns(UserWarning, match="different numbers of training documents"):
        result = _imposters(_corpus({"A": 4, "B": 2, "C": 1}), ["A0"])
    assert result.values["training_documents_per_author"] == {"A": 3, "B": 2, "C": 1}


def test_imposters_is_silent_for_equal_document_counts() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = _imposters(_corpus({"A": 3, "B": 2, "C": 2}), ["A0"])
    assert "training_documents_per_author" not in result.values


@pytest.mark.parametrize("step", [0, -5])
def test_rolling_delta_rejects_non_positive_step(step: int) -> None:
    with pytest.raises(ValueError, match="step must be >= 1"):
        RollingDelta(target_ids=["x"], group_by="author", step=step)


# --- Delta ---


def test_delta_variants_registry() -> None:
    assert sorted(DELTA_VARIANTS) == [
        "argamon_linear",
        "burrows",
        "cosine",
        "eder",
        "eder_simple",
        "quadratic",
    ]


def test_eder_delta_warns_for_features_not_in_frequency_order() -> None:
    corpus = _corpus({"A": 3, "B": 3})
    y = np.array(corpus.metadata_column("author"))
    ngrams = WordNgramExtractor(n=1, scale="zscore").fit_transform(corpus)
    with pytest.warns(UserWarning, match="frequency order"):
        clf = EderDelta().fit(ngrams, y)
    # Fitted on a bare array (as in the runner), the first FeatureMatrix is checked.
    with pytest.warns(UserWarning, match="frequency order"):
        EderDelta().fit(ngrams.X, y).predict(ngrams)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        clf.predict(ngrams)  # one warning per fit
        mfw = MFWExtractor(n=5).fit_transform(corpus)
        EderDelta().fit(mfw, y).predict(mfw)


# --- Consensus ---


@pytest.mark.parametrize("n", [3, 100, 2000])
def test_consensus_matrix_equals_mfw_extractor(n: int) -> None:
    corpus = load_corpus(_FED, metadata=_FED / "metadata.tsv")
    docs = [corpus.documents[i] for i in (7, 0, 3, 11, 5)]
    # An empty text has token count 0.
    docs.append(Document(id="empty", text=""))
    expected = MFWExtractor(n=n, min_df=2, scale="zscore", lowercase=True)
    X = expected.fit_transform(Corpus(documents=docs)).X
    counts = [Counter(expected.tokenise(d.text)) for d in docs]
    np.testing.assert_array_equal(_zscored_mfw(counts, n=n, min_df=2), X)


def test_consensus_tokenises_each_document_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    original = MFWExtractor.tokenise

    def counting(self: MFWExtractor, text: str) -> list[str]:
        calls.append(text)
        return original(self, text)

    monkeypatch.setattr(MFWExtractor, "tokenise", counting)
    corpus = _corpus({"A": 3, "B": 3})
    BootstrapConsensus(mfw_bands=[5, 8], replicates=4).fit_transform(corpus)
    assert calls == [d.text for d in corpus.documents]


def test_newick_quotes_only_labels_that_need_it() -> None:
    assert _build_newick(["fed_01", "x"], {}) == "(fed_01,x);"
    assert _build_newick(["a b", "x"], {}) == "('a b',x);"
    clades = {frozenset(["Jay, John", "x"]): 0.9}
    assert (
        _build_newick(["Jay, John", "Mill (1859)", "O'Neil", "x"], clades)
        == "(('Jay, John',x)0.90,'Mill (1859)','O''Neil');"
    )


# --- Classification ---


def _noise(
    n_per_class: int, classes: str = "ABC", seed: int = 0
) -> tuple[FeatureMatrix, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.repeat(list(classes), n_per_class)
    X = rng.normal(size=(len(y), 6)) + (np.unique(y, return_inverse=True)[1])[:, None]
    order = rng.permutation(len(y))
    return _fm(X[order]), y[order]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", ["logreg", "svm_linear", "svm_rbf", "rf", "hgbm"])
@pytest.mark.parametrize("cv_kind", ["stratified", "loao", "leave_one_text_out"])
def test_cv_equals_cross_val_predict(name: str, cv_kind: str) -> None:
    kwargs = {} if name == "logreg" else {"random_state": 0}
    if name == "hgbm":
        kwargs = {"random_state": 0, "min_samples_leaf": 2, "max_iter": 5}
    elif name == "rf":
        kwargs["n_estimators"] = 10
    fm, y = _noise(5)
    # Class C occurs in group 1 only, so one training fold lacks it.
    groups = np.where(y == "C", 1, np.arange(len(y)) % 3)
    cv = {
        "stratified": StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        "loao": LeaveOneGroupOut(),
        "leave_one_text_out": LeaveOneOut(),
    }[cv_kind]
    clf = build_classifier(name, **kwargs)
    result = cross_validate_bitig(clf, fm, y, cv_kind=cv_kind, groups_from=groups)

    common = {"cv": cv, "groups": groups if cv_kind == "loao" else None}
    np.testing.assert_array_equal(result["predictions"], cross_val_predict(clf, fm.X, y, **common))
    np.testing.assert_array_equal(
        result["proba"], cross_val_predict(clf, fm.X, y, method="predict_proba", **common)
    )
    np.testing.assert_array_equal(result["classes"], ["A", "B", "C"])
    if cv_kind == "loao":
        assert (result["proba"][groups == 1][:, 2] == 0).all()


def test_cv_warns_when_a_training_fold_lacks_a_class() -> None:
    fm, y = _noise(5)
    groups = np.where(y == "C", 1, np.arange(len(y)) % 3)
    with pytest.warns(RuntimeWarning, match="2 of 3 classes"):
        cross_validate_bitig(build_classifier("logreg"), fm, y, cv_kind="loao", groups_from=groups)


def test_cv_fits_each_fold_once(monkeypatch: pytest.MonkeyPatch) -> None:
    fits: list[int] = []
    original = FeatureTransformer.fit

    def counting(self: FeatureTransformer, documents: list, y: object = None):  # type: ignore[no-untyped-def]
        fits.append(len(documents))
        return original(self, documents, y)

    monkeypatch.setattr(FeatureTransformer, "fit", counting)
    corpus = _corpus({"A": 4, "B": 4})
    result = cross_validate_bitig(
        build_classifier("logreg"),
        None,
        np.array(corpus.metadata_column("author")),
        folds=4,
        extractor=MFWExtractor(n=5),
        corpus=corpus,
    )
    assert fits == [6, 6, 6, 6]
    assert result["proba"].shape == (8, 2)


def test_loao_rejects_groups_that_nest_the_target() -> None:
    fm, y = _noise(4, classes="ABCD")
    nationality = np.where(np.isin(y, ["A", "B"]), "x", "y")
    with pytest.raises(ValueError, match="coarsening"):
        cross_validate_bitig(
            build_classifier("logreg"), fm, y, cv_kind="loao", groups_from=nationality
        )


def test_hgbm_warns_when_folds_are_too_small_to_split() -> None:
    fm, y = _noise(8)
    with pytest.warns(UserWarning, match="min_samples_leaf=20 allows no split"):
        cross_validate_bitig(build_classifier("hgbm", max_iter=2), fm, y, folds=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cross_validate_bitig(
            build_classifier("hgbm", max_iter=2, min_samples_leaf=6), fm, y, folds=2
        )


def test_build_classifier_lets_the_caller_override_defaults() -> None:
    assert build_classifier("logreg", max_iter=5000).max_iter == 5000
    assert build_classifier("logreg").max_iter == 2000
    svm = build_classifier("svm_rbf", probability=False)
    assert (svm.kernel, svm.probability) == ("rbf", False)
    with pytest.raises(TypeError, match="kernel"):
        build_classifier("svm_rbf", kernel="linear")

    fm, y = _noise(5)
    result = cross_validate_bitig(svm, fm, y)
    assert result["proba"] is None
    assert result["classes"] is None


# --- Reducers ---


def test_mds_omits_init_when_sklearn_does_not_know_it(monkeypatch: pytest.MonkeyPatch) -> None:
    class OldMDS:
        def __init__(self, n_components: int = 2, *, n_init: object = "warn") -> None: ...

    monkeypatch.setattr("bitig.methods.reduce.MDS", OldMDS)
    assert MDSReducer()._kwargs == {"n_init": 4}


def test_umap_pins_the_present_layout() -> None:
    umap = pytest.importorskip("umap")
    if "compatibility_layout" not in inspect.signature(umap.UMAP).parameters:
        pytest.skip("this umap-learn has only the present layout")
    X = np.random.default_rng(0).normal(size=(20, 5))
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        result = UMAPReducer(random_state=42, n_neighbors=5).fit_transform(_fm(X))
    assert result.params["compatibility_layout"] is True


# --- Bayesian ---


def test_bayesian_message_recommends_raw_counts_only() -> None:
    from bitig.methods.bayesian import BayesianAuthorshipAttributor

    with pytest.raises(ValueError, match="raw counts") as excinfo:
        BayesianAuthorshipAttributor().fit(np.array([[-1.0], [1.0]]), np.array(["a", "b"]))
    assert "l1" not in str(excinfo.value)


def test_hierarchical_comparison_rejects_non_finite_values() -> None:
    pytest.importorskip("pymc")
    from bitig.methods.bayesian import HierarchicalGroupComparison

    X = np.arange(12, dtype=float).reshape(6, 2)
    X[4, 1] = np.nan
    with pytest.raises(ValueError, match=r"\['f1'\].*\['d4'\]"):
        HierarchicalGroupComparison(group_by="g").fit_transform(
            _fm(X), np.array(list("aabbcc")), np.array(list("xxyyyy"))
        )


@pytest.mark.slow
def test_hierarchical_comparison_reports_divergences(monkeypatch: pytest.MonkeyPatch) -> None:
    pm = pytest.importorskip("pymc")
    from bitig.methods.bayesian import HierarchicalGroupComparison

    traces = []
    original = pm.sample

    def recording(*args: object, **kwargs: object) -> object:
        # Large steps make sure that some transitions diverge.
        traces.append(original(*args, **kwargs, target_accept=0.5))
        return traces[-1]

    monkeypatch.setattr(pm, "sample", recording)
    y = np.repeat(list("abcdef"), 3)
    groups = np.where(np.isin(y, list("abc")), "x", "y")
    fm = _fm((np.random.default_rng(0).normal(size=18) + (groups == "x"))[:, None])
    model = HierarchicalGroupComparison(group_by="g", samples=100, tune=50)
    with pytest.warns(UserWarning, match="divergent transitions for feature 'f0'"):
        entry = model.fit_transform(fm, y, groups)["results"][0]
    assert entry["divergences"] == int(traces[0].sample_stats["diverging"].values.sum()) > 0
