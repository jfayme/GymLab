"""Formulation rate law (P2.3): the backend-neutral pH solve against the P2.1 solver, and its
implicit gradients against finite differences."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from gymlab.calibrate.priors import PRIORS
from gymlab.config.loader import read_yaml
from gymlab.kinetics import formulation as fm
from gymlab.kinetics.latent import AcidSystem, solve_ph

ROLES = read_yaml(PRIORS / "her_photocatalysis.yaml")["t6"]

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
        r, _ = fm.relative_rate(c, p, jnp, jax.lax.stop_gradient, ROLES)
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
    r, ph = fm.relative_rate(c, p, jnp, jax.lax.stop_gradient, ROLES)
    assert np.all(np.diff(np.asarray(ph)) > 0) and np.all(np.diff(np.asarray(r)) >= -1e-12)
    assert float(r[-1] / r[0]) < 10.0  # bounded by omega, not ~2,000x (D-042)


def _old_rate(c: dict, p: dict) -> tuple:
    """The rate law as hard-coded before D-056, kept to show the roles reproduce it exactly."""
    na = c["naoh_M"] + 2.0 * c["sodium_silicate_M"]
    systems = [(c["l_cysteine_M"], list(p["pka_cys"]), 1),
               (2.0 * c["sodium_silicate_M"], list(p["pka_si"]), 0)]  # fmt: skip
    ph = fm.solve_ph(na, systems, jnp, jax.lax.stop_gradient)
    al = fm.fractions(-ph * fm.LN10, list(p["pka_cys"]), jnp)
    past2 = al[2] + al[3]
    q_eff = c["l_cysteine_M"] * (p["omega"] * (1.0 - past2) + past2)
    q = q_eff / (q_eff + p["K_Q"])
    return -jnp.expm1(-fm.LN10 * p["a_p10"] * c["p10_gL"]) * q, ph


def test_roles_reproduce_the_hard_coded_rate_law_and_survive_renaming() -> None:
    rng = np.random.default_rng(3)
    c = {"naoh_M": jnp.asarray(rng.uniform(0, 0.5, 40)),
         "sodium_silicate_M": jnp.asarray(rng.uniform(0, 0.03, 40)),
         "l_cysteine_M": jnp.asarray(rng.uniform(0.02, 0.6, 40)),
         "p10_gL": jnp.asarray(rng.uniform(0.2, 1.0, 40))}  # fmt: skip
    p = {"pka_cys": PK_CYS, "pka_si": PK_SI, "omega": 0.2, "K_Q": 0.29, "a_p10": 2.0}
    new, ph = fm.relative_rate(c, p, jnp, jax.lax.stop_gradient, ROLES)
    old, ph_old = _old_rate(c, p)
    assert np.max(np.abs(np.asarray(new) - np.asarray(old))) < 1e-12
    assert np.max(np.abs(np.asarray(ph) - np.asarray(ph_old))) < 1e-12
    # another chemistry with other names: the same numbers when the roles map onto them
    names = {"naoh_M": "koh_M", "sodium_silicate_M": "borate_M", "l_cysteine_M": "tea_M",
             "p10_gL": "dye_gL"}  # fmt: skip
    roles = {
        "absorber": {"concentration": "dye_gL", "parameter": "a_dye"},
        "donor": {"system": "tea", "concentration": "tea_M", "active_from": 2},
        "acid_systems": {
            "tea": {"concentration": "tea_M", "multiplicity": 1, "charge_protonated": 1,
                    "parameter": "pka_tea"},
            "borate": {"concentration": "borate_M", "multiplicity": 2, "charge_protonated": 0,
                       "parameter": "pka_b"},
        },
        "strong_cations": [{"concentration": "koh_M", "charge": 1},
                           {"concentration": "borate_M", "charge": 2}],
    }  # fmt: skip
    c2 = {names[k]: v for k, v in c.items()}
    p2 = {"pka_tea": PK_CYS, "pka_b": PK_SI, "omega": 0.2, "K_Q": 0.29, "a_dye": 2.0}
    renamed, _ = fm.relative_rate(c2, p2, jnp, jax.lax.stop_gradient, roles)
    assert np.max(np.abs(np.asarray(renamed) - np.asarray(new))) < 1e-12


def test_the_her_spec_comes_from_the_configuration() -> None:
    from gymlab.calibrate.formulation_model import T6Spec, baseline_design

    spec = T6Spec.load()
    assert len(spec.amounts) == 10 and spec.amounts[0] == "p10"
    assert np.all(spec.upper == 5.0) and len(spec.pairs) == 45
    base = baseline_design(spec)
    assert float(base["l_cysteine_M"][0]) == 0.0805 and float(base["naoh_M"][0]) == 0.0
