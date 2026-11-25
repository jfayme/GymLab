"""Kinetic engine (P1.1): EXECUTION_PLAN.md Section 5.6 tests 1–4 and 6, and network basics."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from gymlab.kinetics import modules
from gymlab.kinetics.network import (
    Network,
    Reaction,
    ThermodynamicInconsistencyError,
    load_network,
)
from gymlab.kinetics.reduced import reduced_yield
from gymlab.kinetics.solve import make_solver, solve_network
from gymlab.kinetics.templates import (
    dimer_free_catalyst,
    t1_network,
    t1_qss_constants,
    t2_network,
    t2_qss_constants,
    t2_qss_rate,
    t6_network,
    t6_qss_rate,
)

CYCLE = make_solver(modules.t1_cycle_rhs, c_ref=0.1)
CYCLE_CURVE = make_solver(modules.t1_cycle_rhs, c_ref=0.1, n_out=11)


def _cycle(
    values: dict[str, float], s0: float, c0: float, t: float, curve: bool = False
) -> np.ndarray:
    y0 = modules.initial_state(s0, c0, precatalyst=values.get("k_act", 0.0) > 0)
    solver = CYCLE_CURVE if curve else CYCLE
    out = solver(jnp.asarray(y0)[None], jnp.asarray(modules.param_vector(values))[None],
                 jnp.asarray([t]))  # fmt: skip
    return np.asarray(out[0])


# ---- network basics -------------------------------------------------------------------------


def test_compile_stoichiometry_and_conservation() -> None:
    net = t1_network(side=True).compile()
    assert net.stoich.shape == (4, 6)  # bind, bind_rev, turnover, side
    laws = net.conservation_laws()
    s = net.species
    # S + CS + P + X and C + CS are conserved
    for total in ({"S": 1, "CS": 1, "P": 1, "X": 1}, {"C": 1, "CS": 1}):
        v = np.array([total.get(x, 0) for x in s], dtype=float)
        coeffs, *_ = np.linalg.lstsq(laws.T, v, rcond=None)
        assert np.allclose(laws.T @ coeffs, v)


def test_detailed_balance_is_enforced() -> None:
    triangle = Network(
        "tri", ("A", "B", "C"),
        (Reaction("ab", {"A": 1}, {"B": 1}, k="k1", reverse="km1"),
         Reaction("bc", {"B": 1}, {"C": 1}, k="k2", reverse="km2"),
         Reaction("ca", {"C": 1}, {"A": 1}, k="k3", reverse="km3")),
    ).compile()  # fmt: skip
    good = triangle.k_vector({"k1": 2, "km1": 1, "k2": 3, "km2": 1, "k3": 1, "km3": 6})
    triangle.check_detailed_balance(good)
    bad = triangle.k_vector({"k1": 2, "km1": 1, "k2": 3, "km2": 1, "k3": 1, "km3": 1})
    with pytest.raises(ThermodynamicInconsistencyError):
        triangle.check_detailed_balance(bad)
    with pytest.raises(ThermodynamicInconsistencyError):
        solve_network(triangle, [1.0, 0.0, 0.0], bad, 1.0)


def test_network_validation() -> None:
    with pytest.raises(ValueError, match="unknown species"):
        Network("x", ("A",), (Reaction("r", {"A": 1}, {"B": 1}, k="k"),))
    with pytest.raises(ValueError, match="elementary"):
        Network("x", ("A", "B"), (Reaction("r", {"A": 1}, {"B": 1}, k="k", reverse="kr",
                                           orders={"A": 0.5}),))  # fmt: skip


def test_library_loads() -> None:
    net = load_network("summit_snar")
    assert net.species[0] == "dfnb" and len(net.reactions) == 4
    assert "rate_constants" in net.meta


# ---- Section 5.6, test 1: mass balance and non-negativity ---------------------------------


@settings(max_examples=40, deadline=None, derandomize=True,
          suppress_health_check=[HealthCheck.too_slow])  # fmt: skip
@given(
    k_cat=st.floats(0.05, 50), k_side=st.floats(0, 20), K_S=st.floats(0.01, 10),
    inv_K_P=st.floats(0, 50), k_dec=st.floats(0, 2), k_dec2=st.floats(0, 100),
    k_act=st.floats(0, 5), k_side2=st.floats(0, 400), k_over=st.floats(0, 50),
    c0=st.floats(1e-4, 0.02), s0=st.floats(0.02, 0.2), t=st.floats(0.5, 24),
)  # fmt: skip
def test_mass_balance_and_non_negativity(**kw: float) -> None:
    s0, c0, t = kw.pop("s0"), kw.pop("c0"), kw.pop("t")
    y = _cycle(kw, s0, c0, t)[-1]
    assert abs(y[0] + y[1] + y[2] - s0) < 1e-8
    assert abs(y[3] + y[4] + y[5] - c0) < 1e-8
    assert np.all(y > -1e-10)


# ---- Section 5.6, test 2: reduced form against the ODE ------------------------------------


def test_reduced_form_matches_the_plan_check() -> None:
    """Section 5.4: with K_S/S = 500 the ODE gives 0.01376 and the closed form 0.01379."""
    p = {"k_cat": 5.0, "k_side": 1.5, "K_S": 50.0, "k_dec": 0.3}
    ode = _cycle(p, 0.1, 0.05, 6.0)[-1][1] / 0.1
    closed = float(reduced_yield(5.0, 1.5, 0.3, 50.0, 0.05, 6.0))
    assert round(ode, 5) == 0.01376
    assert round(closed, 5) == 0.01379


@pytest.mark.parametrize("ks_over_s", [5_000, 50_000])
def test_reduced_form_equals_ode_in_its_limit(ks_over_s: float) -> None:
    s0 = 0.1
    K_S = ks_over_s * s0
    c0 = 0.05
    # rate constants scaled so the yield stays substantial as K_S grows
    k_cat, k_side, k_dec, t = 5.0 * K_S / 50, 1.5 * K_S / 50, 0.3, 6.0
    ode = _cycle({"k_cat": k_cat, "k_side": k_side, "K_S": K_S, "k_dec": k_dec}, s0, c0, t)
    closed = float(reduced_yield(k_cat, k_side, k_dec, K_S, c0, t))
    assert abs(ode[-1][1] / s0 - closed) / closed < 1e-3


# ---- Section 5.6, test 3: QSS fast paths against the elementary networks ------------------


def test_t1_qss_matches_elementary_network() -> None:
    k = {"k_on": 100.0, "k_off": 50.0, "k2": 5.0, "k2_side": 1.0}
    net = t1_network(side=True).compile()
    s0, c0, t = 0.1, 1e-4, 50.0  # C0 / S0 = 1e-3
    y0 = np.zeros(6)
    y0[net.species_index("S")], y0[net.species_index("C")] = s0, c0
    full = np.asarray(solve_network(net, y0, net.k_vector(k), t, c_ref=0.1, n_out=6))[0]
    q = t1_qss_constants(**k)
    qss = _cycle(q, s0, c0, t, curve=True)
    p_full = full[:, net.species_index("P")]
    p_qss = qss[::2, 1]  # n_out=11 against 6: every other point
    nz = p_full > 1e-6
    assert np.max(np.abs(p_qss[nz] - p_full[nz]) / p_full[nz]) < 0.01


def test_t2_qss_matches_elementary_network() -> None:
    k = {"k1": 200.0, "k_1": 20.0, "k2": 150.0, "k_2": 10.0, "k3": 8.0}
    net = t2_network().compile()
    a0, b0, c0, t = 0.1, 0.15, 1e-4, 100.0
    y0 = np.zeros(6)
    y0[[net.species_index(x) for x in ("A", "B", "C")]] = a0, b0, c0
    full = np.asarray(solve_network(net, y0, net.k_vector(k), t, c_ref=0.1, n_out=6))[0]
    q = t2_qss_constants(**k)

    def rhs(y: jnp.ndarray, p: jnp.ndarray) -> jnp.ndarray:
        r = t2_qss_rate(c0, y[0], y[1], *p)
        return jnp.stack([-r, -r, r])

    qss = np.asarray(make_solver(rhs, c_ref=0.1, n_out=6)(
        jnp.asarray([[a0, b0, 0.0]]), jnp.asarray([[q["k_cat"], q["K_iA"], q["K_A"], q["K_B"]]]),
        jnp.asarray([t])))[0]  # fmt: skip
    p_full = full[1:, net.species_index("P")]
    assert np.max(np.abs(qss[1:, 2] - p_full) / p_full) < 0.01


def test_t6_qss_matches_elementary_network() -> None:
    k = {"k_abs": 0.05, "k0": 1e4, "k_q": 2e3, "k_h": 1e3}  # PC* and PC⁻ short-lived
    net = t6_network().compile()
    pc0, q0, t = 1e-3, 0.1, 100.0
    y0 = np.zeros(6)
    y0[net.species_index("PC")], y0[net.species_index("Q")] = pc0, q0
    full = np.asarray(solve_network(net, y0, net.k_vector(k), t, c_ref=0.1, n_out=6))[0]
    h2_full = full[1:, net.species_index("H2")]

    def rhs(y: jnp.ndarray, p: jnp.ndarray) -> jnp.ndarray:
        r = t6_qss_rate(p[0] * pc0, y[0], p[1], p[2])
        return jnp.stack([-2.0 * r, r])  # two donor molecules per H2

    qss = np.asarray(make_solver(rhs, c_ref=0.1, n_out=6)(
        jnp.asarray([[q0, 0.0]]), jnp.asarray([[k["k_abs"], k["k_q"], k["k0"]]]),
        jnp.asarray([t])))[0]  # fmt: skip
    assert np.max(np.abs(qss[1:, 1] - h2_full) / h2_full) < 0.01


# ---- Section 5.6, test 4: loading behaviour (R10; checks/loading_optimum.py) ---------------

LOADS = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1])


def _yields(values: dict[str, float], s0: float = 0.1, t: float = 5.0) -> np.ndarray:
    return np.array([_cycle(values, s0, c, t)[-1][1] / s0 for c in LOADS])


def test_second_order_deactivation_gives_no_loading_optimum() -> None:
    y = _yields({"k_cat": 50.0, "k_side": 10.0, "K_S": 0.5, "k_dec2": 50.0})
    assert np.all(np.diff(y) > 0)  # yield rises with loading
    ton = y * 0.1 / LOADS
    assert np.all(np.diff(ton) < 0)  # turnover number falls


@pytest.mark.parametrize(
    "values",
    [{"k_cat": 50.0, "K_S": 0.5, "k_dec": 0.2, "k_side2": 400.0},
     {"k_cat": 50.0, "K_S": 0.5, "k_dec": 0.2, "k_over": 20.0}],
    ids=["side_second_order_in_catalyst", "over_reaction"],
)  # fmt: skip
def test_true_loading_optimum(values: dict[str, float]) -> None:
    y = _yields(values)
    best = int(np.argmax(y))
    assert 0 < best < len(LOADS) - 1  # an interior maximum
    assert y[best] - y[-1] > 0.01


# ---- Section 5.6, test 6: dimer closed form ------------------------------------------------


@pytest.mark.parametrize("c_tot,k_d", [(0.05, 1e-3), (1e-4, 10.0), (0.2, 1e-6)])
def test_dimer_closed_form_satisfies_mass_balance(c_tot: float, k_d: float) -> None:
    c = float(dimer_free_catalyst(c_tot, k_d))
    assert abs(c + 2 * c * c / k_d - c_tot) < 1e-10
