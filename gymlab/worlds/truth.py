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

import jax.numpy as jnp
import numpy as np
import pandas as pd

from gymlab.kinetics.rates import gate, ln_k, residual
from gymlab.kinetics.reduced import (
    exposure_first_order,
    exposure_second_order,
    exposure_with_activation,
    structured_yield_jax,
)
from gymlab.worlds.design import Encoded
from gymlab.worlds.params import WorldParams

if TYPE_CHECKING:
    from gymlab.worlds.world import World


def log_rate_constants(params: WorldParams, enc: Encoded) -> np.ndarray:
    """ln k′ (h⁻¹) of every process at every design, (D, P), gate excluded."""
    u = None
    if params.level_effects or params.pair_effects:
        names = list(enc.component_names)
        lvl = [params.level_effects.get(f, np.zeros((int(enc.level_index[:, i].max()) + 1,
                                                       len(params.processes))))
               for i, f in enumerate(names)]  # fmt: skip
        pair_idx = [(names.index(a), names.index(b)) for a, b in params.pair_effects]
        u = residual(jnp.asarray(enc.level_index), [jnp.asarray(x) for x in lvl], pair_idx,
                     [jnp.asarray(x) for x in params.pair_effects.values()])  # fmt: skip
    out = ln_k(params.lfer, jnp.asarray(enc.z), jnp.asarray(params.pairs, dtype=int),
               jnp.asarray(enc.concentration), jnp.asarray(enc.temperature), params.c_ref,
               params.t_ref_c, u)  # fmt: skip
    lk: np.ndarray = np.asarray(out)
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
    x = (field_inputs(enc) - r.centre) / r.scale
    basis = np.sqrt(2.0 / len(r.phase)) * np.cos(x @ r.omega.T + r.phase)  # (D, K)
    out: np.ndarray = (basis @ r.weight) * r.amp
    return out


def gate_factors(params: WorldParams, enc: Encoded) -> dict[str, np.ndarray]:
    """Product of the gate activities acting on each process (AND logic, D-047)."""
    out: dict[str, np.ndarray] = {}
    gates = ([params.gate] if params.gate is not None else []) + list(params.extra_gates)
    for g in gates:
        col = enc.descriptor_names.index(g.descriptor)
        pi = np.asarray(gate(jnp.asarray(enc.z[:, col]), g.theta, g.width, g.sign))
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
    t = jnp.asarray(enc.time_h) if enc.time_h is not None else params.time_h
    load: Any = 1.0
    if enc.loading_pct is not None:  # k' carries C(0): it scales with the loading
        load = jnp.asarray(enc.loading_pct / params.loading_ref)
        kc, ks = kc * load, ks * load
    kd_j = jnp.asarray(kd)
    if params.ln_k_act is not None:
        lam = exposure_with_activation(jnp.exp(params.ln_k_act), kd_j, t)
    elif params.ln_k_dec2_c0 is not None:
        lam = exposure_second_order(kd_j, jnp.exp(params.ln_k_dec2_c0) * load, t)
    else:
        lam = exposure_first_order(kd_j, t)
    c_rel = enc.concentration / params.c_ref
    kappa0 = None if params.kappa0 is None else jnp.asarray(params.kappa0 * c_rel)
    phi = None
    if params.off_cycle is not None:
        comp, a_off, b_off = params.off_cycle
        cols = [m for m, ref in enumerate(enc.descriptor_names) if ref.split(".")[0] == comp]
        phi = jnp.asarray(1.0 + np.exp(a_off + enc.z[:, cols] @ np.asarray(b_off)) * c_rel)
    y = structured_yield_jax(jnp.asarray(kc), jnp.asarray(ks), lam, kappa0=kappa0, phi=phi,
                             template=params.template, b_equiv=params.b_equiv)  # fmt: skip
    return 100.0 * np.asarray(y)


def truth(world: World, designs: pd.DataFrame) -> np.ndarray:
    """The world's noise-free yields at ``designs`` (evaluator, viewer and audit only)."""
    return true_yield(world.params, world.encoder.encode(designs))


def _t2_yield(params: WorldParams, enc: Encoded) -> np.ndarray:
    """T2 cycle with activation and deactivation, solved as an ODE (modules.t2_yield)."""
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
