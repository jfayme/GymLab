"""The measurement model (Sections 6.2 and 9.1).

At noise dial 0 (the calibrated world), unchanged since Phase 1:

    y = clip(μ + ε, 0, y_max),   ε ~ Normal(0, σ_abs + σ_rel · μ)

Above dial 0 (D-067), the plan's decomposition (Section 9.1):

    y = clip(μ (1 + ε_rel) + ε_abs + b_round + d_round, 0, ceiling or y_max)

ε_rel ~ Student-t₃ scaled by σ_rel (already raised by the dial), ε_abs ~ Normal(0, σ_abs),
b_round a per-round offset and d_round a drift (both passed in by the world, which seeds them
per world and round). Process noise acts on the rates before integration (World.measure).

A run fails with probability p_fail and returns no value, flagged. A value below the detection
limit ℓ is reported as "< LOD", not as a number. Above dial 0.5 a detector ceiling caps the
reported value: a saturated reading, as from a detector at the top of its range.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from gymlab.worlds.params import NoiseParams

OK, LOD, FAILED = "ok", "lod", "failed"


@dataclass(frozen=True)
class Observations:
    value: np.ndarray  # yield %, NaN unless status is "ok"
    status: np.ndarray  # "ok", "lod" or "failed"

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"value": self.value, "status": self.status})


def measure(mu: np.ndarray, noise: NoiseParams, rng: np.random.Generator,
            offset: float = 0.0) -> Observations:  # fmt: skip
    mu = np.asarray(mu, dtype=float)
    if noise.t_df is None:  # dial 0: exactly the Phase 1 model (or version 3's bounded form)
        raw = mu + rng.normal(size=mu.shape) * noise.sd(mu)
    elif noise.form == "bounded":  # noise dial on the bounded form: t-tailed, same shape
        raw = mu + rng.standard_t(noise.t_df, size=mu.shape) * noise.sd(mu) + offset
    else:
        e_rel = rng.standard_t(noise.t_df, size=mu.shape) * noise.sigma_rel
        raw = mu * (1.0 + e_rel) + rng.normal(size=mu.shape) * noise.sigma_abs + offset
    top = noise.y_max if noise.ceiling is None else min(noise.y_max, noise.ceiling)
    y = np.clip(raw, 0.0, top)
    failed = rng.random(mu.shape) < noise.p_fail
    below = (y < noise.lod) & ~failed
    status = np.where(failed, FAILED, np.where(below, LOD, OK))
    value = np.where(status == OK, y, np.nan)
    return Observations(value=value, status=status)
