"""Platt calibration: independent of score units, capped, correct for any class balance."""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pytest

from bitig.forensic.lr import CalibratedScorer


def _trials(n_target: int, n_nontarget: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    scores = np.r_[rng.normal(1.5, 1, n_target), rng.normal(0, 1, n_nontarget)]
    return scores, np.r_[np.ones(n_target, int), np.zeros(n_nontarget, int)]


def _uncapped(scorer: CalibratedScorer) -> CalibratedScorer:
    scorer.log_lr_cap_ = None
    return scorer


@pytest.mark.parametrize(("factor", "shift"), [(10.0, 0.0), (100.0, 0.0), (1e-4, 7.0), (-1.0, 0.0)])
def test_platt_lr_does_not_depend_on_score_units(factor: float, shift: float) -> None:
    scores, y = _trials(24, 24)
    probe = np.linspace(-1, 3, 9)
    expected = _uncapped(CalibratedScorer().fit(scores, y)).predict_log_lr(probe)
    scaled = _uncapped(CalibratedScorer().fit(scores * factor + shift, y))
    np.testing.assert_allclose(
        scaled.predict_log_lr(probe * factor + shift), expected, rtol=1e-5, atol=1e-6
    )


def test_platt_fits_the_smoothed_targets_without_a_penalty() -> None:
    """The likelihood equations hold for Platt's targets; a penalty would leave a residual."""
    scores, y = _trials(30, 50)
    probs = CalibratedScorer().fit(scores, y).predict_proba(scores)
    residual = probs - np.where(y == 1, 31 / 32, 1 / 52)
    assert abs(residual.sum()) < 1e-4
    assert abs(residual @ scores) < 1e-4


@pytest.mark.parametrize("n", [4, 10, 48])
def test_platt_lr_is_capped_at_log10_n_with_a_warning(n: int) -> None:
    half = n // 2
    scores = np.r_[np.linspace(60, 100, half), np.linspace(0, 40, half)]
    y = np.r_[np.ones(half), np.zeros(half)]
    scorer = CalibratedScorer(method="platt").fit(scores, y)
    assert scorer.log_lr_cap_ == pytest.approx(np.log10(n))
    with pytest.warns(UserWarning, match="calibration-size cap"):
        out = scorer.predict_log_lr(np.array([-300.0, 300.0]))
    np.testing.assert_allclose(out, [-np.log10(n), np.log10(n)])
    with pytest.warns(UserWarning, match="calibration-size cap"):
        natural = scorer.predict_log_lr(np.array([300.0]), base=np.e)
    assert natural[0] == pytest.approx(np.log(n))


def test_platt_perfect_separation_without_spread_returns_the_smoothed_targets() -> None:
    """Two score values only: an unsmoothed, unpenalised fit would diverge."""
    y = np.r_[np.ones(10, int), np.zeros(30, int)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        probs = CalibratedScorer().fit(y.astype(float), y).predict_proba(np.array([1.0, 0.0]))
    np.testing.assert_allclose(probs, [11 / 12, 1 / 32], atol=1e-5)


@pytest.mark.parametrize("value", [0.0, 0.1, 1e9])
@pytest.mark.parametrize(("n_target", "n_nontarget"), [(2, 2), (30, 70), (2, 500), (500, 2)])
def test_platt_constant_scores_give_lr_one_for_any_balance(
    value: float, n_target: int, n_nontarget: int
) -> None:
    y = np.r_[np.ones(n_target, int), np.zeros(n_nontarget, int)]
    scorer = CalibratedScorer().fit(np.full(y.size, value), y)
    np.testing.assert_allclose(scorer.predict_log_lr(np.array([value, value + 1])), 0, atol=1e-4)
    # The prior is the mean smoothed target, not the plain share of target trials.
    mean_target = (
        n_target * (n_target + 1) / (n_target + 2) + n_nontarget / (n_nontarget + 2)
    ) / y.size
    assert scorer.prior_target_ == pytest.approx(mean_target)


def test_platt_uninformative_unbalanced_scores_give_log_lr_near_zero() -> None:
    """Few target trials, where the smoothed and the plain share of targets differ most."""
    y = np.r_[np.ones(20, int), np.zeros(180, int)]
    means = []
    for seed in range(40):
        scores = np.random.default_rng(seed).normal(size=y.size)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            means.append(CalibratedScorer().fit(scores, y).predict_log_lr(scores).mean())
    assert abs(float(np.mean(means))) < 0.02


@pytest.mark.parametrize("method", ["platt", "isotonic"])
def test_calibration_gives_no_deprecation_warning(method: str) -> None:
    scores, y = _trials(30, 30)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        CalibratedScorer(method=method).fit(scores, y).predict_proba(scores)  # type: ignore[arg-type]


def test_platt_scorer_pickled_by_an_older_version_is_refused() -> None:
    scorer = CalibratedScorer().fit(np.arange(6.0), np.array([0, 0, 1, 0, 1, 1]))
    restored = pickle.loads(pickle.dumps(scorer))
    assert np.array_equal(restored.predict_log_lr([2.0]), scorer.predict_log_lr([2.0]))
    old = {k: v for k, v in scorer.__dict__.items() if k not in ("_mean", "_sd")}
    with pytest.raises(ValueError, match=r"older bitig version.*fit it again"):
        CalibratedScorer.__new__(CalibratedScorer).__setstate__(old)
