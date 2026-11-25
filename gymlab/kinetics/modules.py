"""The catalytic-cycle balance model with switchable modules (EXECUTION_PLAN.md, Sections 5.1, 5.3).

The state is [S, P, X, C0, C, D]: limiting substrate, product, side product, precatalyst,
active catalyst (in QSS, free plus bound) and dead catalyst. Rates:

    r_P    = k_cat · C · S / (K_S · Φ + S)          T1 (T2 uses the ordered two-substrate law)
    r_X    = (k_side / k_cat) · r_P                  side reaction through the same intermediate
    r_X2   = k_side2 · C² · S / (K_S · Φ + S)        option: side pathway second order in catalyst
    r_over = k_over · C · P                          option: catalyst-mediated over-reaction
    Φ      = 1 + P / K_P + B_off / K_off             product inhibition, off-cycle reservoir

    dS/dt  = −r_P − r_X − r_X2            dP/dt  = r_P − r_over
    dX/dt  = r_X + r_X2 + r_over          dC0/dt = −k_act · C0
    dC/dt  = k_act · C0 − k_dec · C − k_dec2 · C²
    dD/dt  = k_dec · C + k_dec2 · C²

The inhibition constants are carried as inverses (``inv_K_P``, ``inv_K_off``), so 0 switches
a module off. A module is off when its constant is 0. S + P + X and C0 + C + D are conserved
exactly.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

import gymlab.kinetics  # noqa: F401  (float64)

STATE = ("S", "P", "X", "C0", "C", "D")
PARAMS = (
    "k_cat", "k_side", "K_S", "inv_K_P", "inv_K_off", "B_off",
    "k_dec", "k_dec2", "k_act", "k_side2", "k_over",
)  # fmt: skip
DEFAULTS = {name: 0.0 for name in PARAMS} | {"K_S": 1.0}


def param_vector(values: dict[str, float]) -> np.ndarray:
    unknown = set(values) - set(PARAMS)
    if unknown:
        raise ValueError(f"unknown cycle parameters {sorted(unknown)}")
    merged = DEFAULTS | values
    return np.asarray([float(merged[p]) for p in PARAMS], dtype=np.float64)


def initial_state(s0: float, c0: float, precatalyst: bool = False) -> np.ndarray:
    """All catalyst active at t = 0, unless it starts as precatalyst (activation module)."""
    return np.asarray([s0, 0.0, 0.0, c0 if precatalyst else 0.0, 0.0 if precatalyst else c0, 0.0])


def t1_cycle_rhs(y: Any, p: Any) -> Any:
    s, prod, _x, c0, c, _d = (jnp.clip(y[i], 0.0, None) for i in range(6))
    k_cat, k_side, K_S, iKP, iKoff, b_off, k_dec, k_dec2, k_act, k_side2, k_over = (
        p[i] for i in range(11)
    )
    phi = 1.0 + prod * iKP + b_off * iKoff
    sat = s / (K_S * phi + s)
    r_p = k_cat * c * sat
    r_x = k_side * c * sat
    r_x2 = k_side2 * c * c * sat
    r_over = k_over * c * prod
    death = k_dec * c + k_dec2 * c * c
    return jnp.stack([
        -r_p - r_x - r_x2,
        r_p - r_over,
        r_x + r_x2 + r_over,
        -k_act * c0,
        k_act * c0 - death,
        death,
    ])  # fmt: skip
