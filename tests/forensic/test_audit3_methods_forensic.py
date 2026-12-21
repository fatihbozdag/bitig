"""Regression tests for input checks in the forensic toolkit."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from bitig.corpus import Corpus, Document
from bitig.features import FeatureMatrix
from bitig.forensic import GeneralImpostors
from bitig.forensic.char_ngrams import CategorizedCharNgramExtractor
from bitig.forensic.lr import CalibratedScorer, log_lr_from_probs_with_priors
from bitig.forensic.metrics import brier, ece, tippett


def _fm(X: np.ndarray, prefix: str) -> FeatureMatrix:  # noqa: N803
    return FeatureMatrix(
        X=X,
        document_ids=[f"{prefix}{i}" for i in range(X.shape[0])],
        feature_names=[f"f{j}" for j in range(X.shape[1])],
        feature_type="synthetic",
    )


def _trial() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    return {
        "questioned": rng.normal(size=(1, 10)),
        "known": rng.normal(size=(3, 10)),
        "impostors": rng.normal(size=(5, 10)),
    }


def _verify(trial: dict[str, np.ndarray]):  # type: ignore[no-untyped-def]
    return GeneralImpostors(n_iterations=10).verify(
        **{name: _fm(X, name[0]) for name, X in trial.items()}
    )


@pytest.mark.parametrize("name", ["questioned", "known", "impostors"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_gi_rejects_non_finite_features(name: str, value: float) -> None:
    trial = _trial()
    trial[name][0, 3] = value
    with pytest.raises(ValueError, match=rf"{name} contains non-finite values.*'f3'"):
        _verify(trial)


@pytest.mark.parametrize("name", ["known", "impostors"])
def test_gi_warns_when_the_questioned_document_is_compared_with_itself(name: str) -> None:
    trial = _trial()
    trial[name][1] = trial["questioned"][0]
    with pytest.warns(UserWarning, match=rf"{name} document\(s\) \['{name[0]}1'\]"):
        _verify(trial)


def test_gi_is_silent_for_distinct_documents() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _verify(_trial())


@pytest.mark.parametrize("y", [[0, 0, 0, 1], [1, 1, 1, 0]])
def test_calibration_needs_two_trials_per_class(y: list[int]) -> None:
    with pytest.raises(ValueError, match="at least 2 trials per class"):
        CalibratedScorer().fit(np.array([0.1, 0.2, 0.3, 0.9]), np.array(y))


@pytest.mark.parametrize("base", [1.0, 0.1])
def test_log_lr_with_priors_rejects_base_up_to_one(base: float) -> None:
    with pytest.raises(ValueError, match="base must be > 1"):
        log_lr_from_probs_with_priors(np.array([0.9]), prior_target=0.5, base=base)


@pytest.mark.parametrize("metric", [ece, brier])
def test_ece_and_brier_reject_unusable_trials(metric) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match=f"{metric.__name__} requires at least one trial"):
        metric(np.array([]), np.array([]))
    for bad in (3.0, np.nan):
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            metric(np.array([bad]), np.array([1]))


def test_ece_returns_a_plain_float() -> None:
    assert type(ece(np.array([0.2, 0.9]), np.array([0, 1]))) is float


def test_tippett_equal_error_is_where_miss_and_false_alarm_rates_meet() -> None:
    log_lrs = np.array([-2.0, -1.0, 0.5, 1.0, 2.0, -0.5])
    y = np.array([0, 0, 0, 1, 1, 1])
    out = tippett(log_lrs, y)
    assert (out["target_cdf"] >= out["nontarget_cdf"]).all()
    at = out["thresholds"].tolist().index(0.5)
    assert 1 - out["target_cdf"][at] == pytest.approx(out["nontarget_cdf"][at])


def test_categories_must_be_a_list_or_tuple() -> None:
    for bad in ({"prefix", "suffix"}, (c for c in ("prefix",)), "prefix"):
        with pytest.raises(TypeError, match="list or tuple"):
            CategorizedCharNgramExtractor(categories=bad)  # type: ignore[arg-type]
    corpus = Corpus(documents=[Document(id="a", text="the running cat")])
    for good in (["prefix", "suffix"], ("prefix", "suffix")):
        assert CategorizedCharNgramExtractor(categories=good).fit_transform(corpus).X.any()
