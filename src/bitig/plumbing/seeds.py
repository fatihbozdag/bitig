"""Derive a seed from a study seed and a label.

`BootstrapConsensus` uses these helpers with the fixed label `"consensus"`. `bitig run` does not
derive a seed per method: it passes the study seed itself to every stochastic method, so two
methods of the same kind share their random draws unless they set their own `seed` /
`random_state`. Reordering methods in a study config does not affect any method's output.
"""

from __future__ import annotations

import hashlib

import numpy as np


def derive_seed(study_seed: int, method_id: str) -> int:
    """Return a deterministic uint32 seed from a study seed and a method id.

    Implemented via sha256 of `f"{study_seed}:{method_id}"`; takes the first 4 bytes as an
    unsigned 32-bit integer, which is what `numpy.random.default_rng` expects.
    """
    digest = hashlib.sha256(f"{study_seed}:{method_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def derive_rng(study_seed: int, method_id: str) -> np.random.Generator:
    """Return a seeded numpy Generator for a given (study_seed, method_id)."""
    return np.random.default_rng(derive_seed(study_seed, method_id))
