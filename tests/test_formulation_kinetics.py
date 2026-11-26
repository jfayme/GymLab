"""Formulation rate law (P2.3): the backend-neutral pH solve against the P2.1 solver, and its
implicit gradients against finite differences."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from gymlab.kinetics import formulation as fm
from gymlab.kinetics.latent import AcidSystem, solve_ph

PK_CYS = [1.96, 8.18, 10.28]
PK_SI = [9.84, 12.5]


def test_ph_matches_the_latent_solver() -> None:
    rng = np.random.default_rng(0)
    naoh, si, cys = rng.uniform(0, 0.9, 50), rng.uniform(0, 0.05, 50), rng.uniform(0.03, 0.8, 50)
    ref = solve_ph(naoh + 2 * si, np.zeros(50),
                   [AcidSystem("cys", tuple(PK_CYS), 1), AcidSystem("si", tuple(PK_SI), 0)],
                   [cys, 2 * si])  # fmt: skip
    got = fm.solve_ph(jnp.asarray(naoh + 2 * si),
                      [(jnp.asarray(cys), PK_CYS, 1), (jnp.asarray(2 * si), PK_SI, 0)],
                      jnp, jax.lax.stop_gradient)  # fmt: skip
    assert np.max(np.abs(np.asarray(got) - ref)) < 1e-8


def test_implicit_gradient_matches_finite_differences() -> None:
    c = {
        "naoh_M": jnp.array([0.0, 0.1, 0.4]),
        "sodium_silicate_M": jnp.array([0.0, 0.01, 0.02]),
        "l_cysteine_M": jnp.array([0.08, 0.3, 0.5]),
        "p10_gL": jnp.array([1.0, 0.5, 0.8]),
    }

    def f(theta: jax.Array) -> jax.Array:
        p = {"pka_cys": [theta[0], theta[1], theta[2]], "pka_si": [theta[3], theta[4]],
             "omega": theta[5], "K_Q": theta[6], "a_p10": theta[7]}  # fmt: skip
        r, _ = fm.relative_rate(c, p, jnp, jax.lax.stop_gradient)
        return jnp.sum(jnp.log(r) * jnp.array([1.0, 2.0, 3.0]))

    theta = jnp.array([*PK_CYS, *PK_SI, 0.2, 0.29, 2.0])
    g = np.asarray(jax.grad(f)(theta))
    h = 1e-6
    fd = np.array([(f(theta.at[i].add(h)) - f(theta.at[i].add(-h))) / (2 * h) for i in range(8)])
    assert np.allclose(g, fd, rtol=1e-4, atol=1e-6), (g, fd)


def test_more_base_more_donor_until_saturation() -> None:
    p = {"pka_cys": PK_CYS, "pka_si": PK_SI, "omega": 0.2, "K_Q": 0.29, "a_p10": 2.0}
    naoh = jnp.linspace(0.0, 0.4, 9)
    c = {"naoh_M": naoh, "sodium_silicate_M": jnp.zeros(9), "l_cysteine_M": jnp.full(9, 0.3),
         "p10_gL": jnp.ones(9)}  # fmt: skip
    r, ph = fm.relative_rate(c, p, jnp, jax.lax.stop_gradient)
    assert np.all(np.diff(np.asarray(ph)) > 0) and np.all(np.diff(np.asarray(r)) >= -1e-12)
    assert float(r[-1] / r[0]) < 10.0  # bounded by omega, not ~2,000x (D-042)
