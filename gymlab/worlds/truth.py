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

from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
import pandas as pd

from gymlab.kinetics.rates import gate, ln_k, residual
from gymlab.kinetics.reduced import reduced_yield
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
    return np.asarray(out)


def gate_activity(params: WorldParams, enc: Encoded) -> np.ndarray:
    if params.gate is None:
        return np.ones(enc.z.shape[0])
    g = params.gate
    col = enc.descriptor_names.index(g.descriptor)
    return np.asarray(gate(jnp.asarray(enc.z[:, col]), g.theta, g.width, g.sign))


def true_yield(params: WorldParams, enc: Encoded) -> np.ndarray:
    """Noise-free yield (%, 0–100) at every design."""
    lk = log_rate_constants(params, enc)
    k = np.exp(lk)
    pi = gate_activity(params, enc)
    kc = k[:, params.process_index("cat")]
    ks = k[:, params.process_index("side")]
    kd = k[:, params.process_index("dec")]
    if params.gate is not None:
        if "cat" in params.gate.targets:
            kc = kc * pi
        if "side" in params.gate.targets:
            ks = ks * pi
    y = reduced_yield(jnp.asarray(kc), jnp.asarray(ks), jnp.asarray(kd), 1.0, 1.0,
                      params.time_h)  # fmt: skip
    return 100.0 * np.asarray(y)


def truth(world: World, designs: pd.DataFrame) -> np.ndarray:
    """The world's noise-free yields at ``designs`` (evaluator, viewer and audit only)."""
    return true_yield(world.params, world.encoder.encode(designs))
