"""The measurement model (Sections 6.2 and 9.1), at noise dial 0.

    y = clip(μ + ε, 0, 100),   ε ~ Normal(0, σ_abs + σ_rel · μ)

A run fails with probability p_fail and returns no value, flagged. A value below the
detection limit ℓ is reported as "< LOD", not as a number. The rest of the noise dial
(Student-t errors, round offsets, drift, process noise, detector ceiling) comes in Phase 3
(P3.1).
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


def measure(mu: np.ndarray, noise: NoiseParams, rng: np.random.Generator) -> Observations:
    mu = np.asarray(mu, dtype=float)
    sigma = noise.sigma_abs + noise.sigma_rel * mu
    y = np.clip(mu + rng.normal(size=mu.shape) * sigma, 0.0, noise.y_max)
    failed = rng.random(mu.shape) < noise.p_fail
    below = (y < noise.lod) & ~failed
    status = np.where(failed, FAILED, np.where(below, LOD, OK))
    value = np.where(status == OK, y, np.nan)
    return Observations(value=value, status=status)
