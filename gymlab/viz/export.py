"""World export for the viewer (EXECUTION_PLAN.md, Section 10).

``export_world`` evaluates the world's truth on:

- the full candidate pool, with a simulated measurement at the world's noise setting, each
  process's ln k′, the gate activity and each factor's contribution to ln k′_cat;
- a fine grid (``FINE`` × ``FINE``) over every pair of continuous factors, as a slice at the
  categorical levels of the global optimum and as a profile that maximises over the
  categorical levels;
- one-dimensional slices of each process rate along each continuous factor, at the optimum.

It also records the local optima and basins on the candidate graph, and the landscape
fingerprint (viz.fingerprint). The viewer reads truth, so it is evaluator-side. The test checks
every exported truth value against ``truth()`` for the same design.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd

from gymlab.viz.fingerprint import basins, candidate_graph, fingerprint, local_optima
from gymlab.worlds.design import candidate_pool
from gymlab.worlds.measurement import OK
from gymlab.worlds.truth import gate_activity, log_rate_constants, truth
from gymlab.worlds.world import World

FINE = 60


def _round(a: Any, nd: int = 6) -> Any:
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def factor_roles(world: World) -> tuple[list[str], list[str]]:
    cat = [n for n, f in world.config.factors.items() if f.role == "component"]
    cont = [n for n, f in world.config.factors.items() if f.role in ("amount", "condition")]
    return cat, cont


def contributions(world: World, designs: pd.DataFrame) -> dict[str, list[float]]:
    """Each component factor's contribution to ln k′_cat: Σ_m β_cat,m z_m over its descriptors
    (matching terms and residual effects are reported as totals)."""
    enc = world.encoder.encode(designs)
    p = world.params
    cat = p.process_index("cat")
    beta = np.asarray(p.lfer.beta)[cat]
    out: dict[str, list[float]] = {}
    for f in factor_roles(world)[0]:
        cols = [m for m, ref in enumerate(enc.descriptor_names) if ref.split(".")[0] == f]
        out[f] = _round(enc.z[:, cols] @ beta[cols], 4)
    return out


def export_world(world: World, measured: pd.Series | None = None, seed: int = 0,
                 fine: int = FINE) -> dict[str, Any]:  # fmt: skip
    """Everything the viewer shows, as plain JSON-able data. ``measured`` (aligned with the
    candidate pool) adds real measurements for a calibration world's parity plot."""
    pool = candidate_pool(world.config)
    cat, cont = factor_roles(world)
    y = truth(world, pool)
    obs = world.measure(pool, round_index=seed)
    sim = np.where(obs.status == OK, obs.value, 0.0)
    enc = world.encoder.encode(pool)
    lnk = log_rate_constants(world.params, enc)
    g = candidate_graph(pool, cat, cont)
    opt = local_optima(y, g)
    ends = basins(y, g)
    best = int(opt[np.argmax(y[opt])]) if opt.size else int(np.argmax(y))
    out: dict[str, Any] = {
        "world_id": world.world_id,
        "identity": world.identity,
        "chemistry": world.config.chemistry,
        "factors": {
            "categorical": {f: [str(v) for v in pool[f].unique()] for f in cat},
            "continuous": {f: _round(sorted(pool[f].unique())) for f in cont},
        },
        "processes": list(world.params.processes),
        "noise": {
            "sigma_abs": world.params.noise.sigma_abs,
            "sigma_rel": world.params.noise.sigma_rel,
            "form": world.params.noise.form,
            "lod": world.params.noise.lod,
        },
        "pool": {
            "designs": {
                c: (pool[c].astype(str).tolist() if c in cat else _round(pool[c]))
                for c in pool.columns
            },
            "truth": _round(y),
            "simulated": _round(sim),
            "ln_k": {p: _round(lnk[:, i], 4) for i, p in enumerate(world.params.processes)},
            "gate": _round(gate_activity(world.params, enc), 4),
            "contribution": contributions(world, pool),
            "basin": ends.tolist(),
        },
        "optima": {"indices": opt.tolist(), "best": best},
        "fingerprint": fingerprint(pool, y, cat, cont, g),
    }
    if measured is not None:
        out["pool"]["measured"] = _round(measured.to_numpy(dtype=float))
    best_row = pool.iloc[best]
    surfaces = []
    for a, b in itertools.combinations(cont, 2):
        va = np.round(np.linspace(pool[a].min(), pool[a].max(), fine), 6)
        vb = np.round(np.linspace(pool[b].min(), pool[b].max(), fine), 6)
        mesh = pd.DataFrame([(x, z) for x in va for z in vb], columns=[a, b])
        slice_d = mesh.assign(**{f: best_row[f] for f in cat})
        for f in cont:
            if f not in (a, b):
                slice_d[f] = best_row[f]
        sl = truth(world, slice_d[pool.columns])
        prof = np.full(len(mesh), -np.inf)
        combos = pool[cat].drop_duplicates()
        for _, combo in combos.iterrows():
            d = mesh.assign(**{f: combo[f] for f in cat})
            for f in cont:
                if f not in (a, b):
                    d[f] = best_row[f]
            prof = np.maximum(prof, truth(world, d[pool.columns]))
        surfaces.append({"x": a, "y": b, "xs": _round(va), "ys": _round(vb),
                         "slice": _round(sl.reshape(fine, fine)),
                         "profile": _round(prof.reshape(fine, fine)),
                         "slice_at": {f: str(best_row[f]) for f in cat}})  # fmt: skip
    out["surfaces"] = surfaces
    slices = []
    for f in cont:
        vs = np.round(np.linspace(pool[f].min(), pool[f].max(), fine), 6)
        d = pd.DataFrame([best_row.to_dict()] * fine)
        d[f] = vs
        e = world.encoder.encode(d[pool.columns])
        lk = log_rate_constants(world.params, e)
        procs = world.params.processes
        slices.append({
            "factor": f,
            "values": _round(vs),
            "truth": _round(truth(world, d[pool.columns])),
            "ln_k": {p: _round(lk[:, i], 4) for i, p in enumerate(procs)},
        })  # fmt: skip
    out["slices"] = slices
    return out


def truth_points(data: dict[str, Any]) -> list[tuple[dict[str, Any], float]]:
    """Every (design, exported truth value) pair in an export, for the truth-equality test."""
    pts = []
    d = data["pool"]["designs"]
    cols = list(d)
    for i, v in enumerate(data["pool"]["truth"]):
        pts.append(({c: d[c][i] for c in cols}, v))
    return pts
