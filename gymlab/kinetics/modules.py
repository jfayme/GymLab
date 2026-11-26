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


# ---- T2 (two substrates, ordered) with the same modules -------------------------------------
#
# State [A, B, P, X, C0, C, D]: A is limiting. The ordered rate law (templates.t2_qss_rate)
# replaces the T1 saturation; the side reaction runs through the same intermediate, and the
# catalyst lifecycle (activation, first- and second-order deactivation) is as for T1.

T2_STATE = ("A", "B", "P", "X", "C0", "C", "D")
T2_PARAMS = ("k_cat", "k_side", "K_iA", "K_A", "K_B", "k_dec", "k_dec2", "k_act")


def t2_param_vector(values: dict[str, float]) -> np.ndarray:
    unknown = set(values) - set(T2_PARAMS)
    if unknown:
        raise ValueError(f"unknown T2 parameters {sorted(unknown)}")
    merged = {name: 0.0 for name in T2_PARAMS} | {"K_iA": 1.0, "K_A": 1.0, "K_B": 1.0} | values
    return np.asarray([float(merged[p]) for p in T2_PARAMS], dtype=np.float64)


def t2_initial_state(a0: float, b0: float, c0: float, precatalyst: bool = True) -> np.ndarray:
    return np.asarray(
        [a0, b0, 0.0, 0.0, c0 if precatalyst else 0.0, 0.0 if precatalyst else c0, 0.0]
    )


def t2_cycle_rhs(y: Any, p: Any) -> Any:
    a, b, _prod, _x, c0, c, _d = (jnp.clip(y[i], 0.0, None) for i in range(7))
    k_cat, k_side, k_ia, k_a, k_b, k_dec, k_dec2, k_act = (p[i] for i in range(8))
    sat = a * b / (k_ia * k_b + k_b * a + k_a * b + a * b)
    r_p = k_cat * c * sat
    r_x = k_side * c * sat
    death = k_dec * c + k_dec2 * c * c
    return jnp.stack([
        -r_p - r_x, -r_p - r_x, r_p, r_x, -k_act * c0, k_act * c0 - death, death,
    ])  # fmt: skip


_T2_SOLVERS: dict[tuple[float, str], Any] = {}


def t2_yield(params: Any, a0: float, b0: float, c0: Any, t: Any) -> Any:
    """Fractional yield of P on A for D designs: params (D, 8) in T2_PARAMS order, c0 and t (D,).

    One jitted, vmapped ODE solve. The world's truth and the PyMC model (through
    pytensor.wrap_jax) both call this function, so the two cannot drift apart. It uses the
    explicit Tsit5 solver: the T2 cycle is not stiff over the prior range, and Tsit5 agrees with
    Kvaerno5 to about 4e-8 M while its gradients, which NUTS needs, are 12 times cheaper (D-035).

    A design whose solve fails (stiff, far outside the prior, as NUTS warm-up can propose)
    returns NaN, which NUTS rejects (D-037). ``t2_yield_checked`` re-solves such designs with
    Kvaerno5 for the world's truth.
    """
    return _t2_solve(params, a0, b0, c0, t, "tsit5")


def _t2_solve(params: Any, a0: float, b0: float, c0: Any, t: Any, method: str) -> Any:
    from gymlab.kinetics.solve import SolverSettings, make_solver

    key = (a0, method)
    if key not in _T2_SOLVERS:
        settings = SolverSettings(method=method, nan_on_failure=method == "tsit5")
        _T2_SOLVERS[key] = make_solver(t2_cycle_rhs, c_ref=a0, settings=settings)
    d = params.shape[0]
    zeros = jnp.zeros(d)
    y0 = jnp.stack([jnp.full(d, a0), jnp.full(d, b0), zeros, zeros, c0, zeros, zeros], axis=1)
    out = _T2_SOLVERS[key](y0, params, t)
    return out[:, -1, 2] / a0


def t2_yield_checked(params: Any, a0: float, b0: float, c0: Any, t: Any) -> np.ndarray:
    """``t2_yield`` with every failed design re-solved by Kvaerno5, which raises if it too fails."""
    y = np.array(t2_yield(params, a0, b0, c0, t))
    bad = np.flatnonzero(~np.isfinite(y))
    if bad.size:
        p, c, tt = (jnp.asarray(np.asarray(x)[bad]) for x in (params, c0, t))
        y[bad] = np.asarray(_t2_solve(p, a0, b0, c, tt, "kvaerno5"))
    return y
