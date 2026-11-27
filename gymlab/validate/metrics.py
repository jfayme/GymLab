"""Validation metrics M1–M7 (EXECUTION_PLAN.md, Section 7) and their summaries.

Per subsample, on the validation tier unless the definition says "full grid":

- M1 rank agreement: Spearman ρ of predicted against measured yield (also on measured non-zero
  points, and Kendall τ-b);
- M2 top-5% recall: T = the measured top 5% of the full grid with all ties at the cut-off;
  T̂ = the same number of predicted best over the full grid; recall = |T ∩ T̂| / |T|;
- M3 optimum placement: measured percentile of the predicted best condition of the full grid;
- M4 mean absolute error;
- M5 coverage of the 90% posterior predictive interval of the reported value (noise and
  censoring included);
- M6 dead-zone detection: AUC of P(reported zero) for the measured zeros;
- M7 trend agreement: (a) per categorical factor, the predicted best level is in the measured
  top half of that factor's levels by marginal mean; (b) per descriptor with a clear measured
  trend (|Spearman| ≥ 0.5 between descriptor and measured level means), the predicted trend
  has the same sign.

"Predicted" is the posterior mean of the noise-free yield. Summaries: median, 10–90% range
and a bootstrap 90% interval on the median (1,000 resamples, seeded). They are robustness
summaries, not significance tests (R7).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

TOP_SHARE = 0.05
TREND_MIN = 0.5
BOOTSTRAP = 1000
BOOT_SEED = 20261125


@dataclass(frozen=True)
class Predictions:
    """Full-grid point predictions and validation-tier predictive summaries."""

    mean: np.ndarray  # (N,) posterior mean of the noise-free yield, full grid
    q05: np.ndarray  # (V,) 5% quantile of the reported value, validation rows
    q95: np.ndarray  # (V,)
    p_zero: np.ndarray  # (V,) P(reported value is 0, i.e. below the detection limit)


def top_set(y: np.ndarray, share: float = TOP_SHARE) -> np.ndarray:
    """Indices of the top ``share`` of y, with all ties at the cut-off."""
    k = int(np.floor(share * len(y)))
    cut = np.sort(y)[::-1][k - 1]
    return np.flatnonzero(y >= cut)


def trend_sign(x: np.ndarray, y: np.ndarray) -> float:
    r = stats.spearmanr(x, y).statistic
    return float(r) if np.isfinite(r) else 0.0


def _m3v(y: np.ndarray, mean: np.ndarray, val: np.ndarray) -> float:
    rows = np.flatnonzero(val)
    best = int(rows[np.argmax(mean[rows])])
    return float(stats.percentileofscore(y[rows], y[best], kind="weak"))


def subsample_metrics(grid: pd.DataFrame, y: np.ndarray, val: np.ndarray, pred: Predictions,
                      lod: float, components: list[str],
                      level_descriptors: dict[str, pd.DataFrame]) -> dict[str, Any]:  # fmt: skip
    """All per-subsample metrics. ``val``: boolean mask of the validation rows of the grid;
    ``level_descriptors[factor]``: descriptor values per level (rows = level names)."""
    yv, mv = y[val], pred.mean[val]
    nz = yv > 0
    top = top_set(y)
    order = np.argsort(-pred.mean, kind="stable")
    t_hat = order[: len(top)]
    best = int(order[0])
    out: dict[str, Any] = {
        "M1_spearman": float(stats.spearmanr(mv, yv).statistic),
        "M1_spearman_nonzero": float(stats.spearmanr(mv[nz], yv[nz]).statistic),
        "M1_kendall_tau_b": float(stats.kendalltau(mv, yv, variant="b").statistic),
        "M2_top5_recall": len(set(top) & set(t_hat.tolist())) / len(top),
        "M3_best_percentile": float(stats.percentileofscore(y, y[best], kind="weak")),
        "M3_best_in_top5": bool(best in set(top.tolist())),
        # change 7 (D-075): the predicted best among the validation rows only, so a model that
        # reproduces its own calibration points gains nothing from them
        "M3v_best_percentile": _m3v(y, pred.mean, val),
        "M3v_best_in_top5": _m3v(y, pred.mean, val) >= 95.0,
        "M4_mae": float(np.mean(np.abs(mv - yv))),
        "M5_coverage90": float(np.mean((yv >= pred.q05) & (yv <= pred.q95))),
        "M6_deadzone_auc": float(roc_auc_score(yv == 0.0, pred.p_zero))
        if 0 < (yv == 0.0).sum() < len(yv) else float("nan"),
    }  # fmt: skip
    m7a, m7b = {}, {}
    for f in components:
        meas = pd.Series(y).groupby(grid[f].to_numpy()).mean()
        prd = pd.Series(pred.mean).groupby(grid[f].to_numpy()).mean()
        top_half = set(meas.sort_values(ascending=False).index[: int(np.ceil(len(meas) / 2))])
        m7a[f] = bool(prd.idxmax() in top_half)
        for d in level_descriptors.get(f, pd.DataFrame()).columns:
            x = level_descriptors[f].loc[meas.index, d].to_numpy(dtype=float)
            r_meas = trend_sign(x, meas.to_numpy())
            if abs(r_meas) >= TREND_MIN:
                m7b[f"{f}.{d}"] = bool(np.sign(trend_sign(x, prd.to_numpy())) == np.sign(r_meas))
    out["M7a"] = m7a
    out["M7b"] = m7b
    out["M7a_all"] = all(m7a.values())
    out["M7b_all"] = all(m7b.values()) if m7b else True
    return out


def summarise(values: list[float], seed: int = BOOT_SEED) -> dict[str, float]:
    """Median, 10–90% range and bootstrap 90% interval of the median."""
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {"n": 0, "median": float("nan"), "q10": float("nan"), "q90": float("nan"),
                "ci_lo": float("nan"), "ci_hi": float("nan")}  # fmt: skip
    rng = np.random.default_rng(seed)
    boot = np.median(rng.choice(v, size=(BOOTSTRAP, v.size), replace=True), axis=1)
    return {
        "n": int(v.size),
        "median": float(np.median(v)),
        "q10": float(np.quantile(v, 0.1)),
        "q90": float(np.quantile(v, 0.9)),
        "ci_lo": float(np.quantile(boot, 0.05)),
        "ci_hi": float(np.quantile(boot, 0.95)),
    }


def reported_quantiles(
    samples: np.ndarray, lod: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """From measurement draws (S, V) on the measured scale: censor (< ℓ reported as 0; above 100
    as 100), then 5% and 95% quantiles and P(reported zero)."""
    rep = np.where(samples < lod, 0.0, np.minimum(samples, 100.0))
    return (
        np.quantile(rep, 0.05, axis=0),
        np.quantile(rep, 0.95, axis=0),
        np.mean(rep == 0.0, axis=0),
    )
