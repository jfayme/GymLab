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
from dataclasses import replace
from math import prod
from typing import Any

import numpy as np
import pandas as pd

from gymlab.worlds.design import GEOMETRIC, candidate_pool, component_levels, numeric_levels
from gymlab.worlds.dials import descriptor_share
from gymlab.worlds.measurement import FAILED, OK
from gymlab.worlds.params import GateParams, WorldParams
from gymlab.worlds.truth import true_yield, truth
from gymlab.worlds.world import World

FINE = 21  # points per continuous factor
FAILED_CODE = 65535  # a failed run in the packed measured round
MAX_DESIGNS = 400_000  # the grid is coarsened below this, whatever the configuration

# What-if edits of a showcase world's parameters (D-066), each with its allowed range. Rates are
# multipliers on k′ (the prior's ±1.5 sd in ln k spans about ×0.2–×4.5, so ×0.05–×20 is wide);
# energies are kJ/mol within the prior's truncation [30, 180]; scales multiply the descriptor
# slopes (β, γ) or the per-level and per-pair effects; the gate is on or off, with its
# descriptor, position θ (z), width and sign.
EDITS: dict[str, tuple[float, float]] = {
    "k_cat": (0.05, 20.0), "k_side": (0.05, 20.0), "k_dec": (0.05, 20.0),
    "E_cat": (30.0, 180.0), "E_side": (30.0, 180.0), "E_dec": (30.0, 180.0),
    "time_h": (0.25, 96.0), "beta_scale": (0.0, 2.0), "re_scale": (0.0, 2.0),
    "gate_theta": (-3.0, 3.0), "gate_width": (0.1, 2.0), "gate_sign": (-1.0, 1.0),
}  # fmt: skip
EDIT_TEXT = ("gate", "gate_desc")  # "on"/"off"; a "factor.descriptor" reference


def check_edits(args: dict[str, Any], descriptors: tuple[str, ...]) -> dict[str, Any]:
    """Validated edits from request arguments (unknown keys and out-of-range values refused)."""
    out: dict[str, Any] = {}
    for k, v in args.items():
        if k in EDITS:
            lo, hi = EDITS[k]
            x = float(v)
            if not np.isfinite(x) or not lo <= x <= hi:
                raise ValueError(f"{k} must lie in [{lo:g}, {hi:g}]")
            out[k] = round(x, 4)
        elif k == "gate":
            if v not in ("on", "off"):
                raise ValueError("gate must be on or off")
            out[k] = v
        elif k == "gate_desc":
            if v not in descriptors:
                raise ValueError(f"gate_desc must be one of {list(descriptors)}")
            out[k] = v
        else:
            raise ValueError(f"unknown parameter {k!r}")
    if "gate_sign" in out:
        out["gate_sign"] = 1.0 if out["gate_sign"] >= 0 else -1.0
    return out


def apply_edits(params: WorldParams, edits: dict[str, Any]) -> WorldParams:
    """A showcase world's parameters with what-if edits (the real engine computes the rest)."""
    if not edits:
        return params
    lf = params.lfer
    alpha = np.array(lf.alpha, dtype=float)
    energy = np.array(lf.energy, dtype=float)
    beta = np.array(lf.beta, dtype=float)
    gamma = np.array(lf.gamma, dtype=float)
    for j, p in enumerate(params.processes):
        if f"k_{p}" in edits:
            alpha[j] += np.log(edits[f"k_{p}"])
        if f"E_{p}" in edits:
            energy[j] = edits[f"E_{p}"]
    s = edits.get("beta_scale", 1.0)
    lfer = lf._replace(alpha=alpha, energy=energy, beta=beta * s, gamma=gamma * s)
    r = edits.get("re_scale", 1.0)
    changes: dict[str, Any] = {
        "lfer": lfer,
        "level_effects": {f: np.asarray(a) * r for f, a in params.level_effects.items()},
        "pair_effects": {k: np.asarray(a) * r for k, a in params.pair_effects.items()},
    }
    if "time_h" in edits:
        changes["time_h"] = float(edits["time_h"])
    if edits.get("gate") == "off":
        changes.update(gate=None, extra_gates=())
    elif edits.get("gate") == "on":
        g = params.gate
        changes["gate"] = GateParams(
            descriptor=edits.get("gate_desc", g.descriptor if g else ""),
            theta=float(edits.get("gate_theta", g.theta if g else 0.0)),
            width=float(edits.get("gate_width", g.width if g else 0.3)),
            sign=float(edits.get("gate_sign", g.sign if g else 1.0)),
            targets=g.targets if g else ("cat",),
        )
    return replace(params, **changes)


def model_summary(params: WorldParams, descriptors: tuple[str, ...]) -> dict[str, Any]:
    """The parameters the explorer's sliders start from (values of this world)."""
    g = params.gate
    gate = None
    if g is not None:
        gate = {"descriptor": g.descriptor, "theta": round(g.theta, 3),
                "width": round(g.width, 3), "sign": g.sign}  # fmt: skip
    energies = np.asarray(params.lfer.energy, dtype=float)
    return {
        "processes": list(params.processes),
        "energy": {p: round(float(energies[j]), 2) for j, p in enumerate(params.processes)},
        "time_h": float(params.time_h),
        "gate": gate,
        "gate_descriptors": list(descriptors),
    }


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
    enc = world.encoder.encode(designs)
    del designs  # release large string DataFrame before allocating output arrays
    y = true_yield(world.params, enc)
    # one measured round over the same grid (noise dial, D-067): failed runs as the sentinel
    obs = world._measure_encoded(enc, round_index=0, precomputed_mu=y)
    del enc
    measured = np.where(obs.status == OK, obs.value, 0.0)
    measured_u16 = np.clip(np.round(measured * 100.0), 0, 65534).astype("<u2")
    measured_u16[obs.status == FAILED] = FAILED_CODE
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
        "model": model_summary(world.params, tuple(world.encoder.descriptor_names)),
        "shape": shape,
        "scale": 0.01,
        "yield_u16": _pack(y),
        "measured_u16": base64.b64encode(measured_u16.tobytes()).decode("ascii"),
        "failed_code": FAILED_CODE,
        "grid_max": round(float(np.max(y)), 2),
        "layers": list(world.layers),
        "names_hidden": bool(world.name_map()),
        "mechanistic_share": round(descriptor_share(world.params, world.encoder.encode(pool)), 3),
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
