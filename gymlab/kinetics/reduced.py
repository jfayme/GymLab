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

import numpy as np

import gymlab.kinetics  # noqa: F401  (float64 when JAX is installed)


def _xp(xp: Any, *vals: Any) -> Any:
    """Resolve array backend: explicit ``xp``, jax.numpy if any input is JAX, else NumPy."""
    if xp is not None:
        return xp
    if any(type(v).__module__.startswith(("jax", "jaxlib")) for v in vals):
        import jax.numpy as jnp

        return jnp
    return np


def _identity(x: Any) -> Any:
    return x


def catalyst_exposure(k_dec: Any, t: Any) -> Any:
    """Λ = ∫₀ᵗ C(τ)/C(0) dτ = (1 − e^{−k_dec t}) / k_dec, with the k_dec → 0 limit t."""
    xp = _xp(None, k_dec, t)
    small = xp.abs(k_dec * t) < 1e-8
    safe = xp.where(small, 1.0, k_dec)
    return xp.where(small, t * (1.0 - 0.5 * k_dec * t), -xp.expm1(-safe * t) / safe)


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
    xp = _xp(None, k_cat, k_side, k_dec, K_S, c0, t, gate)
    kc = k_cat * c0 / K_S
    ks = k_side * c0 / K_S
    lam = catalyst_exposure(k_dec, t)
    total = kc + ks
    return kc / total * -xp.expm1(-total * gate * lam)


# ---- Extensions for structure selection (P1.6; docs/decisions.md, D-038) --------------------
#
# All keep a closed form, so NUTS never needs the ODE for the Shields model family.
#
# Product inhibition (S ≪ K_S): the rate is k′ S / (1 + P/K_P). Both pathways run through the
# same intermediate, so P = f (S0 − S) with selectivity f = k′_cat / (k′_cat + k′_side). With
# s = S/S0, κ = f S0 / K_P and τ = (k′_cat + k′_side) π Λ, the separable equation integrates to
#
#     (1 + κ) ln s + κ (1 − s) = −τ,
#
# solved for u = ln s by Newton's method from u = −τ (the uninhibited solution). h(u) is
# concave and increasing with h′ ≥ 1 for u ≤ 0, so the iteration rises monotonically to the
# root. Gradients come from one final Newton step on the converged value (implicit function
# theorem), not from the unrolled iterations.
#
# Off-cycle reservoir: a component B_off traps the catalyst, Φ = 1 + B_off/K_off (the QSS
# model's Φ, kinetics.modules). For S ≪ K_S·Φ every catalytic rate, and κ, is divided by Φ.
#
# Template T2 (two substrates, both far below their binding constants, B in excess b = B0/S0):
# ds/dτ = −s (b − 1 + s)/b, so s = q (b − 1)/(1 − q) with q = exp(−(b − 1) τ / b) / b.

NEWTON_ITERATIONS = 12


def log_remaining_inhibited(tau: Any, kappa: Any, xp: Any, stop_gradient: Any) -> Any:
    """u = ln(S/S0) solving (1 + κ) u + κ (1 − eᵘ) = −τ; ``xp`` is jax.numpy or pytensor.tensor."""

    def h(u: Any) -> Any:
        return (1.0 + kappa) * u + kappa * -xp.expm1(u) + tau

    def dh(u: Any) -> Any:
        return 1.0 + kappa - kappa * xp.exp(u)

    u = stop_gradient(-tau)
    k_sg, t_sg = stop_gradient(kappa), stop_gradient(tau)
    for _ in range(NEWTON_ITERATIONS):
        u = u - ((1.0 + k_sg) * u + k_sg * -xp.expm1(u) + t_sg) / (1.0 + k_sg - k_sg * xp.exp(u))
    u = stop_gradient(u)
    return u - h(u) / dh(u)


def converted_fraction_t2(tau: Any, b: float, xp: Any) -> Any:
    """1 − s for template T2 with B in excess (b = B0/S0 > 1)."""
    if b <= 1.0:
        raise ValueError("the T2 closed form needs the second substrate in excess (b > 1)")
    q = xp.exp(-(b - 1.0) * tau / b) / b
    # 1 − s = (1 − q − q (b − 1)) / (1 − q) = (1 − b q) / (1 − q)
    return -xp.expm1(-(b - 1.0) * tau / b) / (1.0 - q)


def structured_yield(
    k_cat: Any,
    k_side: Any,
    lam: Any,
    xp: Any,
    stop_gradient: Any,
    kappa0: Any = None,
    phi: Any = None,
    template: str = "T1",
    b_equiv: float | None = None,
) -> Any:
    """Fraction converted to product (0–1) for gated pseudo-first-order k′ (h⁻¹) and Λ (h).

    kappa0 = S0/K_P (product inhibition, None = off); phi = 1 + B_off/K_off (off-cycle, None =
    off); template "T1" or "T2". T2 with product inhibition has no closed form here.
    """
    if phi is not None:
        k_cat, k_side = k_cat / phi, k_side / phi
    total = k_cat + k_side
    f = k_cat / total
    tau = total * lam
    if template == "T2":
        if kappa0 is not None:
            raise ValueError("template T2 with product inhibition is not supported")
        if b_equiv is None:
            raise ValueError("template T2 needs the B equivalents as a fixed condition (D-056)")
        return f * converted_fraction_t2(tau, b_equiv, xp)
    if template != "T1":
        raise ValueError(f"unknown template {template!r}")
    if kappa0 is None:
        return f * -xp.expm1(-tau)
    kappa = f * kappa0 if phi is None else f * kappa0 / phi
    return f * -xp.expm1(log_remaining_inhibited(tau, kappa, xp, stop_gradient))


def structured_yield_jax(k_cat: Any, k_side: Any, lam: Any, **kw: Any) -> Any:
    import jax
    import jax.numpy as jnp

    return structured_yield(k_cat, k_side, lam, jnp, jax.lax.stop_gradient, **kw)


def structured_yield_np(k_cat: Any, k_side: Any, lam: Any, **kw: Any) -> Any:
    return structured_yield(k_cat, k_side, lam, np, _identity, **kw)


# ---- Lifecycle modules in closed form (P1.12; docs/decisions.md, D-045) -------------------
#
# Λ = ∫₀ᵗ C(τ)/C(0) dτ, the catalyst's effective exposure, replaces the first-order Λ:
#
# - activation (precatalyst → active at k_act, death at k_dec):
#       C/C0 = k_act/(k_act − k_dec) · (e^{−k_dec t} − e^{−k_act t})
#       Λ    = k_act/(k_act − k_dec) · [(1 − e^{−k_dec t})/k_dec − (1 − e^{−k_act t})/k_act]
#   with the limit k_act = k_dec = k: Λ = (1 − e^{−kt}(1 + kt))/k;
# - second-order deactivation (dC/dt = −k_dec C − k_dec2 C², from C0):
#       Λ = ln(1 + k_dec2 C0 (1 − e^{−k_dec t})/k_dec) / (k_dec2 C0).
#
# The two together have no closed form here; P1.12 compares them one at a time.


def exposure_first_order(k_dec: Any, t: Any, xp: Any = None) -> Any:
    """(1 − e^{−k_dec t})/k_dec for either backend, with the k_dec → 0 limit t."""
    xp = _xp(xp, k_dec, t)
    small = xp.abs(k_dec * t) < 1e-8
    safe = xp.where(small, 1.0, k_dec)
    return xp.where(small, t * (1.0 - 0.5 * k_dec * t), -xp.expm1(-safe * t) / safe)


def exposure_with_activation(k_act: Any, k_dec: Any, t: Any, xp: Any = None) -> Any:
    """Λ with a precatalyst activated at k_act (either backend)."""
    xp = _xp(xp, k_act, k_dec, t)
    diff = k_act - k_dec
    close = xp.abs(diff) < 1e-6 * xp.maximum(k_act, 1e-12)
    safe = xp.where(close, 1.0, diff)
    general = (
        k_act / safe * (exposure_first_order(k_dec, t, xp) - exposure_first_order(k_act, t, xp))
    )
    k = 0.5 * (k_act + k_dec)
    exact = -(xp.expm1(-k * t) + k * t * xp.exp(-k * t)) / xp.maximum(k, 1e-300)
    limit = xp.where(k * t < 1e-8, 0.5 * k * t * t, exact)
    return xp.where(close, limit, general)


def exposure_second_order(k_dec: Any, k_dec2_c0: Any, t: Any, xp: Any = None) -> Any:
    """Λ with second-order deactivation; k_dec2_c0 = k_dec2 · C(0) (h⁻¹; either backend)."""
    xp = _xp(xp, k_dec, k_dec2_c0, t)
    u = exposure_first_order(k_dec, t, xp)
    small = k_dec2_c0 * u < 1e-10
    safe = xp.where(small, 1.0, k_dec2_c0)
    return xp.where(small, u, xp.log1p(safe * u) / safe)
