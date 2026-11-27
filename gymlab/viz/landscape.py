"""The world explorer's data (D-065): a world's true yield over every combination of its component
levels × a fine grid of each continuous factor, packed compactly for the browser.

The explorer slices this in the browser, so moving a slider or changing the axes needs no server
call; only a new world or a new dial setting does. Values are true, noise-free yields in units of
0.01%, as little-endian uint16, base64-encoded. Designs are ordered as the product of the factors
in configuration order (components first, then continuous factors), the last varying fastest.
The real candidate pool is sent too, at its own exact levels, so the explorer can mark where real
experiments lie and report the pool's optimum.

The viewer reads truth, so it is evaluator-side (CLAUDE.md). The website serves only showcase
worlds, whose seeds episodes never draw.
"""

from __future__ import annotations

import base64
from math import prod
from typing import Any

import numpy as np
import pandas as pd

from gymlab.worlds.design import GEOMETRIC, candidate_pool, component_levels, numeric_levels
from gymlab.worlds.truth import truth
from gymlab.worlds.world import World

FINE = 21  # points per continuous factor
MAX_DESIGNS = 400_000  # the grid is coarsened below this, whatever the configuration


def _pack(y: np.ndarray) -> str:
    u = np.clip(np.round(np.asarray(y, dtype=float) * 100.0), 0, 65535).astype("<u2")
    return base64.b64encode(u.tobytes()).decode("ascii")


def unpack(b64: str) -> np.ndarray:
    """The inverse of the packing, in % yield (for tests and tools)."""
    return np.frombuffer(base64.b64decode(b64), dtype="<u2").astype(float) / 100.0


def grid_values(world: World, fine: int = FINE) -> dict[str, np.ndarray]:
    """The fine grid of each continuous factor over its design range (geometric for time and
    loading, as the candidate pool's levels)."""
    cfg = world.config
    num = numeric_levels(cfg)
    n_cat = prod(len(v) for v in component_levels(cfg).values())
    n = fine
    while num and n > 5 and n_cat * n ** len(num) > MAX_DESIGNS:
        n -= 2
    out = {}
    for f, levels in num.items():
        lo, hi = min(levels), max(levels)
        space = np.geomspace if cfg.quantity_of(f) in GEOMETRIC and lo > 0 else np.linspace
        # the real levels are grid points too, so the explorer's markers sit on the surface
        out[f] = np.union1d(np.round(space(lo, hi, n), 6), np.round(levels, 6))
    return out


def designs_on_grid(world: World, fine: int = FINE) -> tuple[pd.DataFrame, list[int]]:
    """Every component combination × the continuous grid, in the packed order."""
    comp = component_levels(world.config)
    grids = grid_values(world, fine)
    axes: list[tuple[str, np.ndarray]] = [(f, np.asarray(v)) for f, v in comp.items()]
    axes += [(f, v) for f, v in grids.items()]
    shape = [len(v) for _, v in axes]
    idx = np.indices(shape).reshape(len(shape), -1)
    designs = pd.DataFrame({f: v[idx[i]] for i, (f, v) in enumerate(axes)})
    return designs, shape


def landscape(world: World, fine: int = FINE) -> dict[str, Any]:
    cfg = world.config
    comp = component_levels(cfg)
    grids = grid_values(world, fine)
    designs, shape = designs_on_grid(world, fine)
    y = truth(world, designs)
    pool = candidate_pool(cfg)
    yp = truth(world, pool)
    best = int(np.argmax(yp))
    y_cut = float(cfg.measurement.fraction(0.10))
    factors: list[dict[str, Any]] = []
    for f, levels in comp.items():
        table = world.encoder.z_tables.get(f)
        descs = list(cfg.factors[f].descriptors)
        values = {}
        if table is not None and descs:  # each level's standardised descriptors (labels, order)
            z = table.loc[levels, descs].to_numpy(dtype=float)
            values = {lv: [round(float(x), 4) for x in z[k]] for k, lv in enumerate(levels)}
        factors.append({"name": f, "kind": "component", "unit": cfg.factors[f].unit,
                        "levels": levels, "descriptors": descs, "z": values})  # fmt: skip
    for f, v in grids.items():
        factors.append({"name": f, "kind": "continuous", "unit": cfg.factors[f].unit,
                        "levels": [float(x) for x in v],
                        "pool_levels": [float(x) for x in sorted(pool[f].unique())]})  # fmt: skip
    return {
        "world_id": world.world_id,
        "chemistry": cfg.chemistry,
        "dials": dict(world.identity.get("dials", {})) if isinstance(world.identity, dict) else {},
        "factors": factors,
        "shape": shape,
        "scale": 0.01,
        "yield_u16": _pack(y),
        "grid_max": round(float(np.max(y)), 2),
        "pool": {
            "yield_u16": _pack(yp),
            "best": {
                **{
                    c: (str(pool.iloc[best][c]) if c in comp else float(pool.iloc[best][c]))
                    for c in pool.columns
                },
                "yield": round(float(yp[best]), 2),
            },
            "median": round(float(np.median(yp)), 2),
            "inactive_share": round(float(np.mean(yp < y_cut)), 4),
            "y_cut": y_cut,
        },
    }
