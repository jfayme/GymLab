"""Calibration subsamples (EXECUTION_PLAN.md, Section 6.6).

Two designs: random, and space-filling by greedy maximin over standardised descriptors and
conditions, with one-hot categorical levels scaled to unit distance. Counts: n_cal = 50 with
30 random and 30 space-filling subsamples; n_cal = 25 and 100 with 10 of each (learning
curve), so 100 fits per world. Shields version 3 adds 200, 400 and 800 with 10 of each (Arm A,
D-075): 160 fits. Each subsample is seeded by (seed, n_cal, kind, index).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from gymlab.worlds.design import Encoded

PLAN = ((50, 30), (25, 10), (100, 10))  # (n_cal, subsamples of each kind)
# Arm A of the data-requirements study (D-075): the learning curve to 800 points, appended so
# every earlier subsample keeps its place in the plan and so its seed. Shields version 3 only.
LEARNING_CURVE_V3 = ((200, 10), (400, 10), (800, 10))
KINDS = ("random", "spacefill")
SEED = 20261125


@dataclass(frozen=True)
class Subsample:
    n_cal: int
    kind: str
    index: int
    rows: tuple[int, ...]

    @property
    def key(self) -> str:
        return f"n{self.n_cal}_{self.kind}_{self.index:02d}"


def features(designs: pd.DataFrame, enc: Encoded, components: list[str],
             conditions: list[str]) -> np.ndarray:  # fmt: skip
    """Standardised descriptors, standardised conditions and one-hot levels at unit distance."""
    cond = designs[conditions].to_numpy(dtype=float)
    cond = (cond - cond.mean(axis=0)) / cond.std(axis=0)
    onehot = [pd.get_dummies(designs[c]).to_numpy(dtype=float) / np.sqrt(2.0) for c in components]
    return np.hstack([enc.z, cond, *onehot])


def greedy_maximin(x: np.ndarray, n: int, rng: np.random.Generator) -> list[int]:
    """Start from a random point; add the point farthest from the chosen set (ties: random)."""
    first = int(rng.integers(len(x)))
    chosen = [first]
    dmin = np.linalg.norm(x - x[first], axis=1)
    for _ in range(n - 1):
        dmin[chosen] = -np.inf
        best = np.flatnonzero(dmin == dmin.max())
        nxt = int(rng.choice(best))
        chosen.append(nxt)
        dmin = np.minimum(dmin, np.linalg.norm(x - x[nxt], axis=1))
    return sorted(chosen)


def subsample(n_pool: int, x: np.ndarray, n_cal: int, kind: str, index: int,
              seed: int = SEED) -> Subsample:  # fmt: skip
    rng = np.random.default_rng(np.random.SeedSequence([seed, n_cal, KINDS.index(kind), index]))
    if kind == "random":
        rows = sorted(int(i) for i in rng.choice(n_pool, n_cal, replace=False))
    elif kind == "spacefill":
        rows = greedy_maximin(x, n_cal, rng)
    else:
        raise ValueError(f"unknown subsample kind {kind!r}")
    return Subsample(n_cal, kind, index, tuple(rows))


MAX_CAL_SHARE = 0.5  # a calibration set may use at most half the data (D-056)


def plan(n_pool: int, x: np.ndarray, seed: int = SEED,
         sizes: tuple[tuple[int, int], ...] = PLAN) -> list[Subsample]:  # fmt: skip
    """All subsamples of ``sizes`` (100 for ``PLAN``), n_cal = 50 first (the main result), then
    the learning curve. Sizes above half the data are left out, so a small data set keeps a
    validation tier at least as large as its calibration set (Shields, 1,728 points, keeps
    every size up to 800, with 928 points left to validate on)."""
    return [subsample(n_pool, x, n_cal, kind, i, seed)
            for n_cal, count in sizes if n_cal <= MAX_CAL_SHARE * n_pool
            for kind in KINDS for i in range(count)]  # fmt: skip
