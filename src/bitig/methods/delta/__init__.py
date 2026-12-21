"""Delta family of distance-based nearest-author-centroid classifiers."""

from bitig.methods.delta.argamon import ArgamonLinearDelta, QuadraticDelta
from bitig.methods.delta.burrows import BurrowsDelta
from bitig.methods.delta.cosine import CosineDelta
from bitig.methods.delta.eder import EderDelta, EderSimpleDelta

# The one table of names accepted for a Delta variant (study.yaml, base_delta=, CLI).
DELTA_VARIANTS: dict[str, type] = {
    "burrows": BurrowsDelta,
    "cosine": CosineDelta,
    "argamon_linear": ArgamonLinearDelta,
    "quadratic": QuadraticDelta,
    "eder": EderDelta,
    "eder_simple": EderSimpleDelta,
}

__all__ = [
    "DELTA_VARIANTS",
    "ArgamonLinearDelta",
    "BurrowsDelta",
    "CosineDelta",
    "EderDelta",
    "EderSimpleDelta",
    "QuadraticDelta",
]
