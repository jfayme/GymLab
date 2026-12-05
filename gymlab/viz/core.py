"""A core world's credentials, for the explorer (D-069).

A core world is a world at dial 0: the model as calibrated, before any dial or invented layer.
Validation (M1-M8, SBC) tests the fitting procedure, not one world, so a single world cannot be
"validated". What one world can show is whether it is a plausible screen, and how its
landscape compares with the real Shields grid on the statistics M9 and M10 use:

- the universal plausibility rules every prior draw must meet (D-051): not dead (95% or more
  of the pool inactive), not saturated (half or more of the pool above 99%);
- the near-best share (pool within 90% of the best) and the experiments random search needs to
  land in it, worked out exactly from that share (no simulation);
- the landscape fingerprint (Appendix D) of one measured round, as M10 measures the real grid;
- the mechanistic share (ln yield explained without the residual effects; plan floor 0.5).

The real grid's values come from ``reports/data/real_grid_v2.json`` (``export_results``), so the
website never needs the Shields data. This module reads truth: it is evaluator-side (viz/).
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REAL = ROOT / "reports" / "data" / "real_grid_v2.json"
TOP = 0.9  # near-best: at least 90% of the best (M9's target)
INACTIVE = 0.10  # inactive below 10% of the reported range (D-047)
SATURATED = 0.99
DEAD_SHARE, SATURATED_SHARE = 0.95, 0.50  # the per-world parts of D-051's rules
BATCH, BUDGET = 5, 300  # as the baselines (gpei.py)


def random_median(n: int, k: int, batch: int = BATCH, budget: int = BUDGET) -> int | None:
    """Experiments (whole batches) by which random search, drawing without replacement from
    ``n`` designs of which ``k`` are near-best, has an even chance of having hit one; None if
    not within ``budget``. P(no hit in the first m) = C(n-k, m) / C(n, m)."""
    p_none = 1.0
    for m in range(1, min(budget, n) + 1):
        p_none *= max(n - k - (m - 1), 0) / (n - (m - 1))
        if p_none <= 0.5:
            return batch * math.ceil(m / batch)
    return None


def shares(y: np.ndarray, full_range: float) -> dict[str, Any]:
    y = np.asarray(y, dtype=float)
    return {
        "inactive_share": float(np.mean(y < INACTIVE * full_range)),
        "saturated_share": float(np.mean(y >= SATURATED * full_range)),
        "near_best_share": float(np.mean(y >= TOP * y.max())) if y.max() > 0 else 1.0,
        "near_best_count": int(np.sum(y >= TOP * y.max())),
    }


_GRAPHS: dict[tuple[Any, ...], Any] = {}
_MAX_GRAPHS = 4  # keep cache bounded when explorer users swap component pools


def _graph(designs: pd.DataFrame, components: list[str], conditions: list[str]) -> Any:
    """The candidate graph (one change apart), built once per pool."""
    from gymlab.viz.fingerprint import candidate_graph

    key = (tuple(components), tuple(conditions), int(pd.util.hash_pandas_object(designs).sum()))
    if key not in _GRAPHS:
        if len(_GRAPHS) >= _MAX_GRAPHS:
            _GRAPHS.pop(next(iter(_GRAPHS)))
        _GRAPHS[key] = candidate_graph(designs, components, conditions)
    return _GRAPHS[key]


def core_metrics(world: Any, designs: pd.DataFrame, components: list[str],
                 conditions: list[str], full_range: float = 100.0) -> dict[str, Any]:  # fmt: skip
    """The core world's statistics (dial 0 is the caller's job: pass the dial-0 world)."""
    from gymlab.viz.fingerprint import CLIFF, fingerprint, yield_mechanistic_share
    from gymlab.worlds.measurement import OK
    from gymlab.worlds.truth import truth

    y = truth(world, designs)
    out: dict[str, Any] = shares(y, full_range)
    out["best_yield"] = float(np.max(y))
    out["random_median"] = random_median(len(y), out["near_best_count"])
    out["dead"] = out["inactive_share"] >= DEAD_SHARE
    out["saturated"] = out["saturated_share"] >= SATURATED_SHARE
    obs = world.measure(designs, round_index=0)
    seen = np.where(obs.status == OK, obs.value, 0.0)  # as M9/M10 read a measured world
    g = _graph(designs, components, conditions)
    out["fingerprint"] = fingerprint(designs, seen, components, conditions, g, CLIFF)
    p = world.params
    mech = truth(replace(world, params=replace(p, level_effects={}, pair_effects={})), designs)
    out["mechanistic_share"] = yield_mechanistic_share(y, mech)
    return out


def real_grid() -> dict[str, Any] | None:
    """The real Shields grid's statistics (exported once; None if not exported)."""
    if not REAL.exists():
        return None
    data: dict[str, Any] = json.loads(REAL.read_text(encoding="utf-8"))
    return data
