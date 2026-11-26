"""Dials (EXECUTION_PLAN.md, Section 9.1): numbers in [0, 1]; at 0 the world is the calibrated
draw. Implemented here: ``sparsity`` (D-048). The plan's noise, roughness, alignment and
hidden-phenomenon dials come in Phase 3.

**Sparsity** sets how skewed the yield landscape is towards low yields: the share of the
candidate pool that is inactive (true yield below ``Y_CUT``, the Sigman y-cut of 10%). Real
screening sets range from well distributed to heavily skewed (Haas, Kalyani and Sigman, Sci.
Adv. 11, eadt3013 (2025), p. 2 and Fig. 1B), and a sparse-hit landscape asks different things
of an agent (exploration with little signal).

It acts on the chemistry, not on the reported numbers: the design-dependent part of ln k′_cat
(descriptor slopes, matching terms and per-level and per-pair effects) is stretched about the
most active design by a factor s ≥ 1,

    ln k′_cat,i  →  α + u_max + s · (u_i − u_max),     u_i = ln k′_cat,i − (α + condition terms),

so the fastest catalyst system keeps its rate and every other system becomes less active (larger
differences between catalysts, as in sparse real screens). No rate rises anywhere, so no yield
rises and the inactive share grows monotonically with s. Temperature and concentration effects,
the side and deactivation processes and the gates are untouched, so activation energies stay
physical. The dial maps to a target inactive share, base + dial · (``MAX_SHARE`` − base), and s
is found by bisection, capped at ``S_MAX``.

Cost, stated plainly: the fastest system is not always the best-yielding one (a side reaction or
the gate can compete there), so the optimum y* can fall. On ten prior worlds at dial 1 it fell
from 59 to 37 and from 78 to 47 in two, by 1 to 13 points in five, and not at all in three. y*
is recomputed for the dialled world, so regret stays fair. Anchoring on the yield optimum instead
was tried and rejected: faster systems then gain activity, the optimum moves and rises (59 to 85,
68 to 100), the share stops being monotone and the target was missed in 7 of 10 worlds. A
transform of the reported yields would keep every ranking and was rejected too (D-048).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np

from gymlab.kinetics.rates import LFER
from gymlab.worlds.design import Encoded
from gymlab.worlds.params import WorldParams
from gymlab.worlds.truth import log_rate_constants, true_yield

Y_CUT = 10.0  # percent-yield default; make_world passes 10% of the configuration's range
MAX_SHARE = 0.9
S_MAX = 4.0
BISECTIONS = 30
KNOWN = ("sparsity",)


def _scaled(params: WorldParams, s: float, u_max: float) -> WorldParams:
    cat = params.process_index("cat")
    lf = params.lfer
    alpha = np.asarray(lf.alpha, dtype=float).copy()
    beta = np.asarray(lf.beta, dtype=float).copy()
    gamma = np.asarray(lf.gamma, dtype=float).copy()
    alpha[cat] += (1.0 - s) * u_max
    beta[cat] *= s
    if gamma.size:
        gamma[cat] *= s
    level = {}
    for f, e in params.level_effects.items():
        e2 = np.asarray(e, dtype=float).copy()
        e2[:, cat] *= s
        level[f] = e2
    pair = {}
    for k, e in params.pair_effects.items():
        e2 = np.asarray(e, dtype=float).copy()
        e2[:, :, cat] *= s
        pair[k] = e2
    lfer = LFER(alpha=jnp.asarray(alpha), beta=jnp.asarray(beta), gamma=jnp.asarray(gamma),
                order=lf.order, energy=lf.energy)  # fmt: skip
    return replace(params, lfer=lfer, level_effects=level, pair_effects=pair)


def design_part(params: WorldParams, pool: Encoded) -> np.ndarray:
    """u_i: the design-dependent part of ln k′_cat (descriptors, matching, residual effects)."""
    cat = params.process_index("cat")
    full = log_rate_constants(params, pool)[:, cat]
    bare = _scaled(params, 0.0, 0.0)  # every design-dependent term of cat set to zero
    return np.asarray(full - log_rate_constants(bare, pool)[:, cat])


def inactive_share(params: WorldParams, pool: Encoded, y_cut: float = Y_CUT) -> float:
    return float(np.mean(true_yield(params, pool) < y_cut))


def apply_sparsity(
    params: WorldParams, pool: Encoded, dial: float, y_cut: float = Y_CUT
) -> tuple[WorldParams, dict[str, float]]:
    if not 0.0 <= dial <= 1.0:
        raise ValueError(f"sparsity dial must be in [0, 1], got {dial}")
    base = inactive_share(params, pool, y_cut)
    if dial == 0.0:
        return params, {"s": 1.0, "inactive_share": base, "target": base}
    target = base + dial * (MAX_SHARE - base)
    u_max = float(np.max(design_part(params, pool)))
    lo, hi = 1.0, S_MAX
    if inactive_share(_scaled(params, hi, u_max), pool, y_cut) <= target:
        s = hi
    else:
        for _ in range(BISECTIONS):
            mid = 0.5 * (lo + hi)
            if inactive_share(_scaled(params, mid, u_max), pool, y_cut) < target:
                lo = mid
            else:
                hi = mid
        s = hi
    out = _scaled(params, s, u_max)
    return out, {"s": s, "inactive_share": inactive_share(out, pool, y_cut), "target": target}


def apply_dials(params: WorldParams, pool: Encoded, dials: dict[str, float],
                y_cut: float = Y_CUT) -> WorldParams:  # fmt: skip
    unknown = set(dials) - set(KNOWN)
    if unknown:
        raise ValueError(f"unknown dials {sorted(unknown)}; implemented: {list(KNOWN)}")
    if dials.get("sparsity", 0.0):
        params, _ = apply_sparsity(params, pool, float(dials["sparsity"]), y_cut)
    return params


def describe(dials: dict[str, Any]) -> str:
    return ", ".join(f"{k} {float(v):g}" for k, v in sorted(dials.items())) or "none"
