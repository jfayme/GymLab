"""Noise-free outcomes of a world. Only evaluator/, viz/ and audit/ may call ``truth``.

EXECUTION_PLAN.md, Section 3.3: a test fails the build if any other package imports or calls
it (tests/test_standing_rules.py). The worlds package uses ``true_yield`` internally to
generate measurements.

For the reduced-form catalysis world (template T1, core cycle; Section 5.4):

    ln k′_j = LFER_j(z, c, T) + u_j(levels)              j ∈ {cat, side, dec}
    k′_cat ← π · k′_cat  (and k′_side if gated), π = σ(s (z_g − θ_g) / w_g)
    yield  = 100 · k′_cat / (k′_cat + k′_side) · (1 − exp(−(k′_cat + k′_side) · Λ))
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from gymlab.kinetics.rates import LFER, gate, ln_k, residual
from gymlab.kinetics.reduced import (
    exposure_first_order,
    exposure_second_order,
    exposure_with_activation,
    structured_yield_np,
)
from gymlab.worlds.design import Encoded
from gymlab.worlds.params import WorldParams

_ROUGH_CHUNK = 4096  # rows per chunk in rough_field to keep peak RAM < 20 MB on fine grids

if TYPE_CHECKING:
    from gymlab.worlds.world import World


def _np_lfer(coef: LFER) -> LFER:
    return LFER(
        alpha=np.asarray(coef.alpha, dtype=np.float64),
        beta=np.asarray(coef.beta, dtype=np.float64),
        gamma=np.asarray(coef.gamma, dtype=np.float64),
        order=np.asarray(coef.order, dtype=np.float64),
        energy=np.asarray(coef.energy, dtype=np.float64),
    )


def log_rate_constants(params: WorldParams, enc: Encoded) -> np.ndarray:
    """ln k′ (h⁻¹) of every process at every design, (D, P), gate excluded."""
    u = None
    if params.level_effects or params.pair_effects:
        names = list(enc.component_names)
        lvl = [
            np.asarray(
                params.level_effects.get(
                    f, np.zeros((int(enc.level_index[:, i].max()) + 1, len(params.processes)))
                ),
                dtype=np.float64,
            )
            for i, f in enumerate(names)
        ]
        pair_idx = [(names.index(a), names.index(b)) for a, b in params.pair_effects]
        pairs_eff = [np.asarray(x, dtype=np.float64) for x in params.pair_effects.values()]
        u = residual(np.asarray(enc.level_index), lvl, pair_idx, pairs_eff)
    out = ln_k(
        _np_lfer(params.lfer),
        np.asarray(enc.z, dtype=np.float64),
        np.asarray(params.pairs, dtype=int),
        np.asarray(enc.concentration, dtype=np.float64),
        np.asarray(enc.temperature, dtype=np.float64),
        params.c_ref,
        params.t_ref_c,
        u,
    )
    lk: np.ndarray = np.asarray(out, dtype=np.float64)
    if params.roughness is not None:  # roughness dial (D-067)
        lk = lk + rough_field(params, enc)
    if params.substrate is not None:  # substrate dial, invented layer (D-072)
        sub = params.substrate
        lk = lk + sub.delta[None, :]
        if sub.coupling_ref is not None:
            z = enc.z[:, enc.descriptor_names.index(sub.coupling_ref)]
            lk = lk + np.outer(z, sub.coupling)
    return lk


def field_inputs(enc: Encoded) -> np.ndarray:
    """The roughness field's inputs: every descriptor, ln c and T (standardised by the field)."""
    return np.column_stack([enc.z, np.log(enc.concentration), enc.temperature])


def rough_field(params: WorldParams, enc: Encoded) -> np.ndarray:
    """(D, P) contribution of the roughness field to ln k′ (zero where amp is zero)."""
    r = params.roughness
    assert r is not None
    x_all = field_inputs(enc)
    n = x_all.shape[0]
    omega_t = np.asarray(r.omega.T, dtype=np.float64)
    weight = np.asarray(r.weight, dtype=np.float64) * (
        np.sqrt(2.0 / len(r.phase)) * np.asarray(r.amp, dtype=np.float64)
    )
    out = np.empty((n, weight.shape[1]), dtype=np.float64)
    for start in range(0, n, _ROUGH_CHUNK):
        end = min(start + _ROUGH_CHUNK, n)
        x = (x_all[start:end] - r.centre) / r.scale
        proj = x @ omega_t
        proj += r.phase
        np.cos(proj, out=proj)
        out[start:end] = proj @ weight
    return out


def gate_factors(params: WorldParams, enc: Encoded) -> dict[str, np.ndarray]:
    """Product of the gate activities acting on each process (AND logic, D-047)."""
    out: dict[str, np.ndarray] = {}
    gates = ([params.gate] if params.gate is not None else []) + list(params.extra_gates)
    for g in gates:
        col = enc.descriptor_names.index(g.descriptor)
        pi = np.asarray(gate(np.asarray(enc.z[:, col], dtype=np.float64), g.theta, g.width, g.sign))
        for t in g.targets:
            out[t] = pi if t not in out else out[t] * pi
    return out


def gate_activity(params: WorldParams, enc: Encoded) -> np.ndarray:
    """Combined gate activity on turnover (1 where no gate acts)."""
    return gate_factors(params, enc).get("cat", np.ones(enc.z.shape[0]))


def true_yield(params: WorldParams, enc: Encoded, shift: np.ndarray | None = None) -> np.ndarray:
    """Noise-free yield (%, 0–100) at every design. ``shift`` (D, P) adds to each ln k′ before
    integration: the noise dial's per-run process noise (D-067); None for the true yield."""
    if params.family == "t2_ode":
        return _t2_yield(params, enc)
    lk = log_rate_constants(params, enc)
    if shift is not None:
        lk = lk + shift
    k = np.exp(lk)
    factors = gate_factors(params, enc)
    kc = k[:, params.process_index("cat")] * factors.get("cat", 1.0)
    if params.parallel is not None:  # hidden phenomenon: a second route the gate does not act on
        cat = params.process_index("cat")
        own = enc.z @ np.asarray(params.lfer.beta)[cat]
        kc = kc + np.exp(lk[:, cat] - own + enc.z @ params.parallel.beta
                         + params.parallel.delta_alpha)  # fmt: skip
    ks = k[:, params.process_index("side")] * factors.get("side", 1.0)
    kd = k[:, params.process_index("dec")]
    t: Any = np.asarray(enc.time_h, dtype=np.float64) if enc.time_h is not None else params.time_h
    load: Any = 1.0
    if enc.loading_pct is not None:  # k' carries C(0): it scales with the loading
        load = np.asarray(enc.loading_pct / params.loading_ref, dtype=np.float64)
        kc, ks = kc * load, ks * load
    kd_a = np.asarray(kd, dtype=np.float64)
    if params.ln_k_act is not None:
        lam = exposure_with_activation(np.exp(params.ln_k_act), kd_a, t, xp=np)
    elif params.ln_k_dec2_c0 is not None:
        lam = exposure_second_order(kd_a, np.exp(params.ln_k_dec2_c0) * load, t, xp=np)
    else:
        lam = exposure_first_order(kd_a, t, xp=np)
    c_rel = enc.concentration / params.c_ref
    kappa0 = None if params.kappa0 is None else np.asarray(params.kappa0 * c_rel, dtype=np.float64)
    phi = None
    if params.off_cycle is not None:
        comp, a_off, b_off = params.off_cycle
        cols = [m for m, ref in enumerate(enc.descriptor_names) if ref.split(".")[0] == comp]
        phi = np.asarray(
            1.0 + np.exp(a_off + enc.z[:, cols] @ np.asarray(b_off)) * c_rel, dtype=np.float64
        )
    y = structured_yield_np(kc, ks, lam, kappa0=kappa0, phi=phi, template=params.template,
                            b_equiv=params.b_equiv)  # fmt: skip
    return 100.0 * np.asarray(y, dtype=np.float64)


def truth(world: World, designs: pd.DataFrame) -> np.ndarray:
    """The world's noise-free yields at ``designs`` (evaluator, viewer and audit only)."""
    return true_yield(world.params, world.encoder.encode(designs))


def _t2_yield(params: WorldParams, enc: Encoded) -> np.ndarray:
    """T2 cycle with activation and deactivation, solved as an ODE (modules.t2_yield)."""
    import jax.numpy as jnp

    from gymlab.kinetics.modules import t2_yield_checked

    if enc.time_h is None or enc.loading_pct is None:
        raise ValueError("the T2 world needs time and catalyst loading as factors")
    k = np.exp(log_rate_constants(params, enc))
    idx = params.process_index
    kc = k[:, idx("cat")] * gate_factors(params, enc).get("cat", 1.0)
    b = params.binding
    d = len(kc)
    p = np.column_stack([kc, k[:, idx("side")], np.full(d, b["K_iA"]), np.full(d, b["K_A"]),
                         np.full(d, b["K_B"]), k[:, idx("dec")], k[:, idx("dec2")],
                         k[:, idx("act")]])  # fmt: skip
    if params.a0_m is None or params.b_equiv is None:
        raise ValueError("the T2 ODE needs substrate_a_M and the B equivalents (D-056)")
    c0 = params.a0_m * enc.loading_pct / 100.0
    y = t2_yield_checked(jnp.asarray(p), params.a0_m, params.a0_m * params.b_equiv,
                         jnp.asarray(c0), jnp.asarray(enc.time_h))  # fmt: skip
    return 100.0 * np.asarray(y)
