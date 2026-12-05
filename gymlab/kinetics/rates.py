"""Rate constants: LFER and Arrhenius terms, the activity gate, matching and residual hooks.

EXECUTION_PLAN.md, Section 5.2. Every rate constant j has one form, in standardised
descriptors z (catalogue-wide scaling, Section 4.3):

    ln k_j = α_j + Σ_m β_jm z_m + Σ_{m<n} γ_j,mn z_m z_n + n_j ln(c / c_ref)
             − (E_j / R)(1/T − 1/T_ref) + u_j(levels)

- γ comes from the pairwise-matching operator and is sparse (only declared pairs).
- u_j is the structured residual: per-level and per-pair effects (Section 6.3), and later the
  roughness field (Phase 3).
- Binding constants use the same form with a binding enthalpy ΔH in place of E.
- At the design centre (z = 0, c = c_ref, T = T_ref, u = 0), ln k_j = α_j exactly, so α and
  the slopes decorrelate.
- The activity gate multiplies k_cat (and k_side if configured):
  π = σ(s · (z_g − θ_g) / w_g), with s = ±1 from the descriptor note.

Temperatures arrive in °C (configuration convention) and are converted to K here.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

import gymlab.kinetics  # noqa: F401  (float64 when JAX is installed)

R_KJ = 8.314462618e-3  # kJ / (mol K)
KELVIN = 273.15


def _is_jax(x: Any) -> bool:
    mod = type(x).__module__
    return mod.startswith("jax") or mod.startswith("jaxlib")


def _xp(*vals: Any) -> Any:
    """Use jax.numpy when any input is a JAX array/tracer; pure NumPy otherwise."""
    if any(_is_jax(v) for v in vals):
        import jax.numpy as jnp

        return jnp
    return np


def to_kelvin(t_celsius: Any) -> Any:
    return t_celsius + KELVIN


def arrhenius_term(e_kjmol: Any, t_celsius: Any, t_ref_celsius: Any) -> Any:
    """−(E / R)(1/T − 1/T_ref): zero at T_ref, positive above it when E > 0."""
    return -(e_kjmol / R_KJ) * (1.0 / to_kelvin(t_celsius) - 1.0 / to_kelvin(t_ref_celsius))


def order_term(order: Any, c: Any, c_ref: Any) -> Any:
    """n · ln(c / c_ref): zero at c_ref."""
    xp = _xp(order, c, c_ref)
    return order * xp.log(c / c_ref)


class LFER(NamedTuple):
    """Coefficients of P processes over M descriptors (a JAX pytree)."""

    alpha: Any  # (P,)
    beta: Any  # (P, M)
    gamma: Any  # (P, Q): one coefficient per declared descriptor pair
    order: Any  # (P,)
    energy: Any  # (P,) kJ/mol (E, or ΔH for a binding constant)


def pair_products(z: Any, pairs: Any) -> Any:
    """z_m · z_n for each declared pair (m, n): (D, M) and (Q, 2) -> (D, Q)."""
    xp = _xp(z, pairs)
    if pairs.shape[0] == 0:
        return xp.zeros((z.shape[0], 0))
    return z[:, pairs[:, 0]] * z[:, pairs[:, 1]]


def ln_k(
    coef: LFER,
    z: Any,
    pairs: Any,
    c: Any,
    t_celsius: Any,
    c_ref: float,
    t_ref_celsius: float,
    u: Any = None,
) -> Any:
    """ln k for D designs and P processes, shape (D, P).

    z: (D, M) standardised descriptors; pairs: (Q, 2) int indices into M; c, t_celsius: (D,);
    u: (D, P) residual effects or None.
    """
    lin = coef.alpha[None, :] + z @ coef.beta.T
    match = pair_products(z, pairs) @ coef.gamma.T if pairs.shape[0] else 0.0
    conc = order_term(coef.order[None, :], c[:, None], c_ref)
    temp = arrhenius_term(coef.energy[None, :], t_celsius[:, None], t_ref_celsius)
    total = lin + match + conc + temp
    return total if u is None else total + u


def gate(z_g: Any, theta: Any, width: Any, sign: float) -> Any:
    """Activity gate π = σ(s · (z_g − θ_g) / w_g), in (0, 1); π = ½ at z_g = θ_g."""
    x = sign * (z_g - theta) / width
    if _is_jax(x) or any(_is_jax(v) for v in (z_g, theta, width)):
        import jax

        return jax.nn.sigmoid(x)
    arr = np.asarray(x, dtype=np.float64)
    pos = arr >= 0.0
    out = np.empty_like(arr)
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    ex = np.exp(arr[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out if np.ndim(x) else float(out)


def residual(level_index: Any, level_effects: list[Any], pair_index: list[tuple[int, int]],
             pair_effects: list[Any]) -> Any:  # fmt: skip
    """Structured residual u for D designs (Section 6.3).

    level_index: (D, F) integer level of each factor; level_effects[f]: (L_f, P) effects;
    pair_index: factor pairs (f, g); pair_effects[q]: (L_f, L_g, P). Returns (D, P).
    """
    xp = _xp(level_index, *level_effects, *pair_effects)
    d = level_index.shape[0]
    p = level_effects[0].shape[1] if level_effects else pair_effects[0].shape[2]
    u = xp.zeros((d, p))
    for f, eff in enumerate(level_effects):
        u = u + eff[level_index[:, f]]
    for (f, g), eff in zip(pair_index, pair_effects, strict=True):
        u = u + eff[level_index[:, f], level_index[:, g]]
    return u
