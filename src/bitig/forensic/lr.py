"""Likelihood-ratio output and score calibration for forensic evidential reporting.

Forensic journals (IJSLL, Language and Law) and courtroom gatekeeping expect evidence framed
as a likelihood ratio — the probability of the evidence under the "same author" hypothesis
divided by its probability under "different author" — and they expect the underlying scorer
to be *calibrated*. Raw classifier posteriors are rarely calibrated well enough to support
LR-based reporting, and classifier outputs are trivially abusable as "probability of guilt"
in ways that misrepresent forensic semantics.

This module provides:

- ``log_lr_from_probs``: convert a calibrated posterior probability p(H1 | E) to a
  log10 likelihood ratio, under the flat-prior assumption. For non-flat priors use
  ``log_lr_from_probs_with_priors``.
- ``CalibratedScorer``: fit a monotone calibrator (Platt / logistic or isotonic) on
  held-out scores and their binary labels, then apply it to new scores. Use this on the
  output of any bitig classifier (or ``GeneralImpostors.verify().values["score"]``) before
  passing to the metrics in ``bitig.forensic.metrics``.

References
----------
Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to
    regularized likelihood methods. Advances in Large Margin Classifiers, 61-74.
Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised
    learning. Proceedings of ICML 2005, 625-632.
"""

from __future__ import annotations

import inspect
import warnings
from typing import Any, Literal

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

CalibrationMethod = Literal["platt", "isotonic"]

ISOTONIC_MIN_PER_CLASS = 20
"""Minimum calibration trials per class for isotonic calibration."""

# "No penalty" for every supported scikit-learn: 1.10 deprecates ``C`` in favour of
# ``alpha`` (= 1/C), 1.8 deprecates ``penalty=None`` and warns about an infinite ``C``.
# With standardised scores a penalty of 1e-12 changes nothing that can be measured.
_NO_PENALTY: dict[str, float] = (
    {"alpha": 0.0} if "alpha" in inspect.signature(LogisticRegression).parameters else {"C": 1e12}
)


def log_lr_from_probs(probs: np.ndarray, *, eps: float = 1e-12, base: float = 10.0) -> np.ndarray:
    """Convert calibrated posteriors p(H1 | E) to log-likelihood ratios, flat-prior case.

    Under flat priors (p(H1) = p(H0) = 0.5), log-LR = log(p / (1 - p)) (the logit). When
    calibrated on a balanced set, this is the forensically-appropriate evidential output.

    Parameters
    ----------
    probs : np.ndarray
        Calibrated probabilities of the target hypothesis, in [0, 1].
    eps : float
        Clip bound to avoid log(0). Defaults to 1e-12.
    base : float
        Logarithm base. Defaults to 10 (the standard forensic convention).

    Returns
    -------
    np.ndarray
        log_base(LR) for each trial.
    """
    probs = np.asarray(probs, dtype=float)
    if not np.all((probs >= 0) & (probs <= 1)):
        raise ValueError("probs must lie in [0, 1]")
    if base <= 1.0:
        raise ValueError("base must be > 1")
    clipped = np.clip(probs, eps, 1.0 - eps)
    logit = np.log(clipped / (1.0 - clipped))
    return logit / np.log(base)  # type: ignore[no-any-return]


def log_lr_from_probs_with_priors(
    probs: np.ndarray, *, prior_target: float, eps: float = 1e-12, base: float = 10.0
) -> np.ndarray:
    """Convert p(H1 | E) to log-LR with a user-specified prior.

    posterior-odds = LR * prior-odds, so LR = posterior-odds / prior-odds.

    Parameters
    ----------
    probs : np.ndarray
        Calibrated probabilities of the target hypothesis, in [0, 1].
    prior_target : float
        Prior probability of H1 used when training the calibrator, in (0, 1).
    """
    if not 0.0 < prior_target < 1.0:
        raise ValueError("prior_target must lie in (0, 1)")
    probs = np.asarray(probs, dtype=float)
    if not np.all((probs >= 0) & (probs <= 1)):
        raise ValueError("probs must lie in [0, 1]")
    if base <= 1.0:
        raise ValueError("base must be > 1")
    clipped = np.clip(probs, eps, 1.0 - eps)
    posterior_odds = clipped / (1.0 - clipped)
    prior_odds = prior_target / (1.0 - prior_target)
    lr = posterior_odds / prior_odds
    return np.log(lr) / np.log(base)  # type: ignore[no-any-return]


class CalibratedScorer:
    """Fit a monotone calibrator mapping raw scores to calibrated posteriors.

    Parameters
    ----------
    method : {"platt", "isotonic"}
        - ``platt``: one-dimensional logistic regression (Platt scaling) on standardised
          scores, without a penalty and with Platt's smoothed targets. Parametric; assumes
          the score-to-probability mapping is sigmoidal. Usable on small calibration sets.
        - ``isotonic``: IsotonicRegression. Non-parametric, monotone. More flexible but
          requires more calibration data: at least ``ISOTONIC_MIN_PER_CLASS`` (20) trials
          per class are enforced; >= 100 per class is advisable.

    Attributes
    ----------
    method : str
    fitted : bool
    log_lr_cap_ : float | None
        Cap on |log10 LR|: ``log10(n)`` for ``n`` calibration trials (``None`` before ``fit``).
    prior_target_ : float
        Share of target trials the calibrator was fitted on, with isotonic's pseudo-trials
        and Platt's smoothed targets counted in. The calibrated posteriors carry this
        prior, so ``predict_log_lr`` divides out its odds: the LR then does not depend on
        how many trials of each class were used (audit 2026-09-26 P2; a 1:9 uninformative
        set gave log10 LR ~ -0.9).

    Notes
    -----
    Platt safeguards. Scores are standardised with the calibration set's mean and standard
    deviation, and no penalty is applied: scikit-learn's default penalty acts on the slope,
    whose size depends on the score's units, so the same trials gave log10 LR = 0.25 on a
    0-1 scale and 5.1 on a 0-100 scale. In place of the penalty, the targets are Platt's
    (1999) ``(n_t + 1) / (n_t + 2)`` and ``1 / (n_n + 2)`` instead of 1 and 0, which keeps
    the fit finite when the classes are perfectly separated. The fit reproduces the mean of
    these targets, so that mean is the prior divided out: scores that carry no information
    give LR = 1 for any class balance. ``|log10 LR|`` is capped as for isotonic (below).

    Isotonic safeguards (audit 2026-09-26 N-P1.11). Plain isotonic regression outputs
    exactly 0 or 1 wherever the extreme calibration bins are pure, which the log-LR
    clip then turned into log10 LR = +/-12 ("extremely strong support") from as few
    as six trials. Here one pseudo-trial per class is added at the opposite extreme
    (a target at the lowest score, a non-target at the highest), so calibrated
    probabilities stay strictly inside (0, 1); and ``|log10 LR|`` is capped at
    ``log10(n)`` for a calibration set of ``n`` trials, a simple empirical bound in
    the spirit of Vergeer et al. (2016)'s ELUB. ``predict_log_lr`` warns when any
    output hits the cap; ``log_lr_cap_`` holds it.
    """

    def __init__(self, *, method: CalibrationMethod = "platt") -> None:
        if method not in ("platt", "isotonic"):
            raise ValueError(f"unknown method {method!r}")
        self.method: CalibrationMethod = method
        self._model: LogisticRegression | IsotonicRegression | None = None
        self.fitted = False
        self.log_lr_cap_: float | None = None
        self.prior_target_: float | None = None
        self._mean = 0.0
        self._sd = 1.0

    def __setstate__(self, state: dict[str, Any]) -> None:
        if state.get("method") == "platt" and state.get("fitted") and "_mean" not in state:
            raise ValueError(
                "this Platt calibrator was fitted by an older bitig version, whose likelihood "
                "ratios depended on the units of the scores; fit it again"
            )
        self.__dict__.update(state)

    def _standardise(self, scores: np.ndarray) -> np.ndarray:
        """Scores in calibration-set standard deviations, as one column (Platt only)."""
        z: np.ndarray = (scores - self._mean) / self._sd
        return z.reshape(-1, 1)

    def fit(self, scores: np.ndarray, y: np.ndarray) -> CalibratedScorer:
        scores = np.asarray(scores, dtype=float).reshape(-1)
        y = np.asarray(y)
        if scores.shape[0] != y.shape[0]:
            raise ValueError("scores and y must have the same length")
        if scores.size < 4:
            raise ValueError("calibration requires at least 4 trials (2 per class)")
        unique_y = np.unique(y)
        if not (len(unique_y) == 2 and set(unique_y.tolist()) <= {0, 1}):
            raise ValueError(f"y must be binary with labels in {{0, 1}}; got {unique_y.tolist()}")
        n_nontarget, n_target = np.bincount(y.astype(int), minlength=2).tolist()
        if min(n_target, n_nontarget) < 2:
            raise ValueError(
                "calibration requires at least 2 trials per class "
                f"(got {n_target} target, {n_nontarget} non-target)"
            )

        if self.method == "platt":
            # Constant scores carry no information. Their computed standard deviation can
            # be a rounding error instead of 0, so test the range.
            self._mean = float(scores.mean())
            self._sd = float(scores.std()) if np.ptp(scores) > 0 else 1.0
            z = self._standardise(scores)
            targets = np.where(
                y.astype(int) == 1, (n_target + 1) / (n_target + 2), 1 / (n_nontarget + 2)
            )
            # LogisticRegression takes labels only: a target t is one trial of class 1 with
            # weight t and one of class 0 with weight 1 - t, which has the same likelihood.
            lr = LogisticRegression(solver="lbfgs", max_iter=1000, tol=1e-8, **_NO_PENALTY)
            lr.fit(
                np.vstack([z, z]),
                np.repeat([1, 0], scores.size),
                sample_weight=np.concatenate([targets, 1 - targets]),
            )
            self._model = lr
            # With a free intercept the fitted probabilities average to the mean target,
            # which is therefore the prior they carry (not the plain share of targets).
            self.prior_target_ = float(np.mean(targets))
        else:
            y_int = y.astype(int)
            if min(n_target, n_nontarget) < ISOTONIC_MIN_PER_CLASS:
                raise ValueError(
                    f"isotonic calibration needs at least {ISOTONIC_MIN_PER_CLASS} trials per "
                    f"class (got {n_target} target, {n_nontarget} non-target); use "
                    "method='platt' for small calibration sets"
                )
            # One pseudo-trial per class at the opposite extreme keeps the end bins
            # mixed, so calibrated probabilities never reach exactly 0 or 1.
            fit_scores = np.concatenate([scores, [scores.min(), scores.max()]])
            fit_y = np.concatenate([y_int, [1, 0]])
            iso = IsotonicRegression(out_of_bounds="clip")
            iso.fit(fit_scores, fit_y)
            self._model = iso
            self.prior_target_ = float(np.mean(fit_y))
        self.log_lr_cap_ = float(np.log10(scores.size))
        self.fitted = True
        return self

    def predict_proba(self, scores: np.ndarray) -> np.ndarray:
        """Return calibrated p(H1 | score) for each input score."""
        if not self.fitted or self._model is None:
            raise RuntimeError("CalibratedScorer not yet fit; call fit(scores, y) first")
        scores = np.asarray(scores, dtype=float).reshape(-1)
        if self.method == "platt":
            assert isinstance(self._model, LogisticRegression)
            probs = self._model.predict_proba(self._standardise(scores))[:, 1]
        else:
            assert isinstance(self._model, IsotonicRegression)
            probs = self._model.predict(scores)
        return np.clip(probs, 0.0, 1.0)  # type: ignore[no-any-return]

    def predict_log_lr(self, scores: np.ndarray, *, base: float = 10.0) -> np.ndarray:
        """Calibrated posteriors → log-LR, with the calibration set's prior odds divided out.

        The result is capped at ``±log_lr_cap_`` (expressed in ``base``); a
        ``UserWarning`` names how many outputs hit it.
        """
        if self.prior_target_ is None:
            raise RuntimeError("CalibratedScorer not yet fit; call fit(scores, y) first")
        log_lr = log_lr_from_probs_with_priors(
            self.predict_proba(scores), prior_target=self.prior_target_, base=base
        )
        if self.log_lr_cap_ is None:
            return log_lr
        cap = self.log_lr_cap_ * np.log(10.0) / np.log(base)
        capped = np.abs(log_lr) >= cap
        if capped.any():
            warnings.warn(
                f"{int(capped.sum())} log-LR value(s) reached the calibration-size cap "
                f"(|log10 LR| <= {self.log_lr_cap_:.2f}); the calibration set cannot "
                "support stronger evidence",
                UserWarning,
                stacklevel=2,
            )
        return np.clip(log_lr, -cap, cap)  # type: ignore[no-any-return]
