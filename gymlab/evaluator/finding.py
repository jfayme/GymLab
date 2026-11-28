"""Finding score of an episode (EXECUTION_PLAN.md, Section 11.2).

Normalised regret after n experiments, r_n = (y* − y_best,n) / (y* − ȳ): y* is the true optimum
over the candidate pool, y_best,n the best **true** value among the designs run so far (so lucky
noise is not rewarded), ȳ the mean true value over the pool. Reported: the curve, its area over
the budget and hits, the distinct designs run whose true value is in the pool's top 1%, counting
near-duplicates once (same categorical levels, continuous factors within one grid step). This
module is evaluator-side: it may read truth.

D-073: designs of one batch run together, so every experiment of a batch gets the batch's best
(the order inside a batch no longer matters); the area runs over the budget, the last regret
carried to the unused experiments (stopping early neither helps nor hurts); an episode with no
run reports no best.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gymlab.worlds.design import candidate_pool
from gymlab.worlds.truth import truth
from gymlab.worlds.world import World

TOP_SHARE = 0.01


def _batch_best(y: np.ndarray, batches: list[int] | None) -> np.ndarray:
    """Best true value so far, the same for every experiment of a batch."""
    sizes = batches if batches else [1] * len(y)
    if sum(sizes) != len(y):
        raise ValueError(f"batch sizes add to {sum(sizes)}, not {len(y)} experiments")
    out, best, start = np.empty(len(y)), -np.inf, 0
    for k in sizes:
        best = max(best, float(np.max(y[start : start + k]))) if k else best
        out[start : start + k] = best
        start += k
    return out


def _distinct_hits(hits: pd.DataFrame, pool: pd.DataFrame) -> int:
    """Hits counted once per neighbourhood: same categorical levels, every continuous factor
    within one grid step of a hit already counted."""
    cont = [c for c in pool.columns if pool[c].dtype.kind in "fi"]
    cat = [c for c in pool.columns if c not in cont]
    step = {c: float(np.min(np.diff(np.unique(pool[c].to_numpy(dtype=float))))) if
            pool[c].nunique() > 1 else 0.0 for c in cont}  # fmt: skip
    kept: list[pd.Series] = []
    for _, row in hits.iterrows():
        near = any(all(str(row[c]) == str(k[c]) for c in cat)
                   and all(abs(float(row[c]) - float(k[c])) <= step[c] + 1e-9 for c in cont)
                   for k in kept)  # fmt: skip
        if not near:
            kept.append(row)
    return len(kept)


def finding(world: World, designs_run: pd.DataFrame, batches: list[int] | None = None,
            budget: int | None = None) -> dict[str, Any]:  # fmt: skip
    pool = candidate_pool(world.config)
    y_pool = truth(world, pool)
    y_star, y_mean = float(np.max(y_pool)), float(np.mean(y_pool))
    cut = float(np.quantile(y_pool, 1.0 - TOP_SHARE))
    if len(designs_run) == 0:
        return {"y_star": round(y_star, 3), "best_true_found": None, "regret": [],
                "regret_area": 1.0, "hits": 0, "top1_cut": round(cut, 3), "n": 0,
                "budget": budget}  # fmt: skip
    y_run = truth(world, designs_run[pool.columns])
    best = _batch_best(y_run, batches)
    span = max(y_star - y_mean, 1e-12)
    regret = np.clip((y_star - best) / span, 0.0, None)
    over = list(regret)
    if budget is not None and len(over) < budget:  # unused budget keeps the last regret
        over += [over[-1]] * (budget - len(over))
    hits = designs_run[pool.columns][y_run >= cut].drop_duplicates()
    return {
        "y_star": round(y_star, 3),
        "best_true_found": round(float(best[-1]), 3),
        "regret": [round(float(r), 4) for r in regret],
        "regret_area": round(float(np.mean(over)), 4),
        "hits": _distinct_hits(hits, pool),
        "top1_cut": round(cut, 3),
        "n": len(designs_run),
        "budget": budget,
    }


def top5_coverage(world: World, designs_run: pd.DataFrame) -> dict[str, Any]:
    """Distinct share of the pool's true top-5% recipes discovered so far (BO coverage metric).

    Repeating the same winning recipe never double-counts coverage; returns aggregate hits,
    total pool top-5% count, coverage percentage, and per-experiment running coverage curve
    (never exposing the hidden yield threshold or individual noiseless yields).
    """
    pool = candidate_pool(world.config)
    y_pool = truth(world, pool)
    cut = float(np.quantile(y_pool, 0.95))
    pool_top5 = max(int(np.sum(y_pool >= cut)), 1)
    if len(designs_run) == 0:
        return {"hits": 0, "pool_top5": pool_top5, "coverage_pct": 0.0, "curve": []}

    cols = list(pool.columns)
    y_run = truth(world, designs_run[cols])
    seen: set[tuple[str, ...]] = set()
    hits = 0
    curve: list[float] = []
    for i in range(len(designs_run)):
        row = designs_run.iloc[i]
        key = tuple(
            f"{float(row[c]):.6g}" if pool[c].dtype.kind in "fi" else str(row[c]) for c in cols
        )
        if key not in seen:
            seen.add(key)
            if float(y_run[i]) >= cut:
                hits += 1
        curve.append(round(100.0 * hits / pool_top5, 2))
    return {
        "hits": hits,
        "pool_top5": pool_top5,
        "coverage_pct": round(100.0 * hits / pool_top5, 1),
        "curve": curve,
    }
