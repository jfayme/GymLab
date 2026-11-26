"""Finding score of an episode (EXECUTION_PLAN.md, Section 11.2).

Normalised regret after n experiments, r_n = (y* − y_best,n) / (y* − ȳ): y* is the true optimum
over the candidate pool, y_best,n the best **true** value among the designs run so far (so lucky
noise is not rewarded), ȳ the mean true value over the pool. Reported: the curve, its area
(mean over the experiments run) and hits, the distinct designs run whose true value is in the
pool's top 1%. This module is evaluator-side: it may read truth.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gymlab.worlds.design import candidate_pool
from gymlab.worlds.truth import truth
from gymlab.worlds.world import World

TOP_SHARE = 0.01


def finding(world: World, designs_run: pd.DataFrame) -> dict[str, Any]:
    pool = candidate_pool(world.config)
    y_pool = truth(world, pool)
    y_star, y_mean = float(np.max(y_pool)), float(np.mean(y_pool))
    if len(designs_run) == 0:
        return {"y_star": y_star, "regret": [], "regret_area": 1.0, "hits": 0, "n": 0}
    y_run = truth(world, designs_run[pool.columns])
    best = np.maximum.accumulate(y_run)
    span = max(y_star - y_mean, 1e-12)
    regret = np.clip((y_star - best) / span, 0.0, None)
    cut = float(np.quantile(y_pool, 1.0 - TOP_SHARE))
    distinct = designs_run[pool.columns].astype(str).agg("|".join, axis=1)
    hit_keys = set(distinct[y_run >= cut])
    return {
        "y_star": round(y_star, 3),
        "best_true_found": round(float(best[-1]), 3),
        "regret": [round(float(r), 4) for r in regret],
        "regret_area": round(float(np.mean(regret)), 4),
        "hits": len(hit_keys),
        "top1_cut": round(cut, 3),
        "n": len(designs_run),
    }
