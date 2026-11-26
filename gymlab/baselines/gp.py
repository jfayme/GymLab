"""Black-box GP baselines for M8 (EXECUTION_PLAN.md, Section 7).

A GP fitted to the same calibration subsample as the grey-box model: Matérn 5/2 with automatic
relevance determination, (a) on the same standardised descriptors and conditions, and (b) on
one-hot levels and standardised conditions. Hyperparameters by maximum marginal likelihood
(scikit-learn, seeded restarts), outcomes normalised. The predictive distribution of a new
measurement is Normal (the white-noise term included); the reported value is censored as the
measurements are (below ℓ reported as 0, above 100 as 100).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from gymlab.validate.metrics import Predictions

RESTARTS = 5


@dataclass(frozen=True)
class GPFeatures:
    name: str  # "descriptors" or "onehot"
    x: np.ndarray  # (N, d) over the full grid


def gp_features(grid: pd.DataFrame, z: np.ndarray, components: list[str],
                conditions: list[str]) -> list[GPFeatures]:  # fmt: skip
    cond = grid[conditions].to_numpy(dtype=float)
    cond = (cond - cond.mean(axis=0)) / cond.std(axis=0)
    onehot = np.hstack([pd.get_dummies(grid[c]).to_numpy(dtype=float) for c in components])
    return [GPFeatures("descriptors", np.hstack([z, cond])),
            GPFeatures("onehot", np.hstack([onehot, cond]))]  # fmt: skip


def fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_all: np.ndarray, val: np.ndarray,
                lod: float, seed: int) -> Predictions:  # fmt: skip
    d = x_train.shape[1]
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * Matern(length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e3), nu=2.5)
              + WhiteKernel(0.1, (1e-6, 1e1)))  # fmt: skip
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=RESTARTS,
                                  random_state=seed)  # fmt: skip
    gp.fit(x_train, y_train)
    mean, sd = gp.predict(x_all, return_std=True)
    m, s = mean[val], np.maximum(sd[val], 1e-9)
    # quantiles of the censored reported value: monotone transform of the Normal quantiles
    z = stats.norm.ppf([0.05, 0.95])
    lo, hi = (np.where(q < lod, 0.0, np.minimum(q, 100.0)) for q in (m + z[0] * s, m + z[1] * s))
    p_zero = stats.norm.cdf((lod - m) / s)
    return Predictions(mean=np.clip(mean, 0.0, 100.0), q05=lo, q95=hi, p_zero=p_zero)
