"""Rate constants (P1.2): centring, signs, gate, matching and residual hooks."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gymlab.config import load_config
from gymlab.kinetics.rates import (
    LFER,
    R_KJ,
    arrhenius_term,
    gate,
    ln_k,
    order_term,
    residual,
    to_kelvin,
)

ROOT = Path(__file__).resolve().parents[1]
T_REF, C_REF = 105.0, 0.1


def _coef(p: int = 2, m: int = 3, q: int = 1) -> LFER:
    rng = np.random.default_rng(0)
    return LFER(
        alpha=jnp.asarray(rng.normal(size=p)),
        beta=jnp.asarray(rng.normal(size=(p, m))),
        gamma=jnp.asarray(rng.normal(size=(p, q))),
        order=jnp.asarray([1.0, 0.5][:p]),
        energy=jnp.asarray([80.0, 100.0][:p]),
    )


def test_centre_gives_alpha_exactly() -> None:
    coef = _coef()
    z = jnp.zeros((4, 3))
    out = ln_k(coef, z, jnp.asarray([[0, 1]]), jnp.full(4, C_REF), jnp.full(4, T_REF), C_REF, T_REF)
    assert np.allclose(out, np.broadcast_to(coef.alpha, (4, 2)), atol=0, rtol=0)


def test_arrhenius_term_matches_plain_arrhenius() -> None:
    e = 80.0
    for t in (90.0, 120.0):
        expected = np.log(
            np.exp(-e / (R_KJ * to_kelvin(t))) / np.exp(-e / (R_KJ * to_kelvin(T_REF)))
        )
        assert np.isclose(float(arrhenius_term(e, t, T_REF)), expected, rtol=1e-12)
    assert float(arrhenius_term(e, 120.0, T_REF)) > 0 > float(arrhenius_term(e, 90.0, T_REF))
    assert float(arrhenius_term(e, T_REF, T_REF)) == 0.0


def test_order_term() -> None:
    assert np.isclose(float(order_term(1.5, 0.2, 0.1)), 1.5 * np.log(2.0))
    assert float(order_term(1.0, C_REF, C_REF)) == 0.0


def test_beta_signs_and_sparse_matching() -> None:
    coef = LFER(alpha=jnp.zeros(1), beta=jnp.asarray([[0.5, -0.5, 0.0]]),
                gamma=jnp.asarray([[0.3]]), order=jnp.zeros(1), energy=jnp.zeros(1))  # fmt: skip
    base = jnp.zeros((1, 3))
    c, t = jnp.full(1, C_REF), jnp.full(1, T_REF)
    pairs = jnp.asarray([[0, 2]])

    def f(z: jnp.ndarray) -> float:
        return float(ln_k(coef, z, pairs, c, t, C_REF, T_REF)[0, 0])

    assert f(base.at[0, 0].set(1.0)) > 0  # positive beta raises ln k
    assert f(base.at[0, 1].set(1.0)) < 0  # negative beta lowers it
    assert np.isclose(f(jnp.asarray([[1.0, 0.0, 1.0]])), 0.5 + 0.3)  # matching only on (0, 2)
    assert np.isclose(f(jnp.asarray([[0.0, 1.0, 1.0]])), -0.5)  # no γ for the undeclared pair


def test_gate_direction_and_bounds() -> None:
    z = jnp.linspace(-3, 3, 61)
    up, down = gate(z, 0.5, 0.3, +1.0), gate(z, 0.5, 0.3, -1.0)
    assert np.all(np.diff(np.asarray(up)) > 0) and np.all(np.diff(np.asarray(down)) < 0)
    assert np.all((np.asarray(up) > 0) & (np.asarray(up) < 1))
    assert np.isclose(float(gate(0.5, 0.5, 0.3, 1.0)), 0.5)
    # a narrower width gives a sharper switch
    assert float(gate(0.7, 0.5, 0.05, 1.0)) > float(gate(0.7, 0.5, 0.5, 1.0))


def test_residual_sums_level_and_pair_effects() -> None:
    lig = jnp.asarray([[0.1, 0.0], [0.2, 0.0], [0.3, 0.0]])  # 3 levels, 2 processes
    base = jnp.asarray([[1.0, 0.0], [2.0, 0.0]])
    pair = jnp.zeros((3, 2, 2)).at[2, 1, 0].set(5.0)
    idx = jnp.asarray([[0, 0], [2, 1]])
    u = residual(idx, [lig, base], [(0, 1)], [pair])
    assert np.allclose(u, [[1.1, 0.0], [0.3 + 2.0 + 5.0, 0.0]])


def test_ln_k_is_differentiable() -> None:
    coef = _coef()
    z = jnp.ones((3, 3))

    def loss(alpha: jnp.ndarray) -> jnp.ndarray:
        c = coef._replace(alpha=alpha)
        return jnp.sum(ln_k(c, z, jnp.asarray([[0, 1]]), jnp.full(3, 0.15), jnp.full(3, 90.0),
                            C_REF, T_REF))  # fmt: skip

    g = jax.grad(loss)(coef.alpha)
    assert np.allclose(g, 3.0)  # d/dα of the sum over three designs


@pytest.mark.data
def test_shields_level_descriptors() -> None:
    from gymlab.descriptors.lookup import level_descriptors, phosphine_path

    cfg = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")
    if not phosphine_path(cfg.catalogue).exists():
        pytest.skip(f"phosphine table {cfg.catalogue} not built (gymlab.descriptors.build_v1)")
    z = level_descriptors(cfg)
    # version 3: the ligand's 20 representatives (catalogue v1, D-075)
    assert z["ligand"].shape == (12, 20) and z["base"].shape == (4, 2)
    assert list(z["solvent"].columns) == ["dielectric", "hba"]
    assert not any(frame.isna().any().any() for frame in z.values())
    b = z["base"]
    assert b.loc["KOPiv", "anion_volume"] == b.loc["CsOPiv", "anion_volume"]
    assert b.loc["CsOAc", "cation_radius"] > b.loc["KOAc", "cation_radius"]
    assert b.loc["KOPiv", "anion_volume"] > b.loc["KOAc", "anion_volume"]
    s = z["solvent"]
    assert s.loc["DMAc", "dielectric"] > s.loc["p-Xylene", "dielectric"]
