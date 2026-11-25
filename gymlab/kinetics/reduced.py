"""The reduced form: closed-form yield of the core cycle (EXECUTION_PLAN.md, Section 5.4).

Assumptions: core cycle only, S ≪ K_S, no activation, first-order deactivation, fixed time t.
With k′ = k · C(0) / K_S and the activity gate π:

    Λ   = (1 − exp(−k_dec · t)) / k_dec
    SM  = exp(−(k′_cat + k′_side) · π · Λ)
    P   = k′_cat / (k′_cat + k′_side) · (1 − SM)

This is the calibration fast path. ``tests/test_kinetics.py`` checks it against the ODE.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

import gymlab.kinetics  # noqa: F401  (float64)


def catalyst_exposure(k_dec: Any, t: Any) -> Any:
    """Λ = ∫₀ᵗ C(τ)/C(0) dτ = (1 − e^{−k_dec t}) / k_dec, with the k_dec → 0 limit t."""
    small = jnp.abs(k_dec * t) < 1e-8
    safe = jnp.where(small, 1.0, k_dec)
    return jnp.where(small, t * (1.0 - 0.5 * k_dec * t), -jnp.expm1(-safe * t) / safe)


def reduced_yield(
    k_cat: Any,
    k_side: Any,
    k_dec: Any,
    K_S: Any,
    c0: Any,
    t: Any,
    gate: Any = 1.0,
) -> Any:
    """Fraction of the limiting substrate converted to product (0–1)."""
    kc = k_cat * c0 / K_S
    ks = k_side * c0 / K_S
    lam = catalyst_exposure(k_dec, t)
    total = kc + ks
    return kc / total * -jnp.expm1(-total * gate * lam)
