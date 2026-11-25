"""Engine cross-check against Summit's kinetic benchmarks (P1.1 acceptance: within 1%).

The references are direct transcriptions of Summit's integrands (snar.py, MIT_kin_case*.py,
commit 1de682d; MIT licence), solved two ways: with Summit's own solver call (solve_ivp,
RK45 defaults, including SnAr's clipping of near-zero reactants), and with tight tolerances.
The engine must match the second (the converged solution) within 1e-4 for every product, and
Summit's own output within 1% for the products that are not depleted. Summit's loose
RK45 solve (rtol 1e-3) is itself up to 11% off on a nearly consumed intermediate (para,
about 1.5e-6 M at tau 2 min, 5 equiv, 120 C), where the engine agrees with the converged
solution to 5e-5 (docs/decisions.md, D-032).
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from gymlab.kinetics import summit as sm
from gymlab.kinetics.network import load_network
from gymlab.kinetics.solve import solve_network

TIGHT = {"method": "LSODA", "rtol": 1e-11, "atol": 1e-14}


def _snar_reference(
    tau: float, equiv: float, conc: float, temp: float, rc: dict, tight: bool
) -> np.ndarray:
    k = sm.snar_rate_constants(temp, rc)
    ka, kb, kc, kd = k["k_a"], k["k_b"], k["k_c"], k["k_d"]
    c_i = sm.snar_initial(conc, equiv)

    def f(_t: float, c: np.ndarray) -> list[float]:
        c = c.copy()
        if not tight:  # Summit snar.py: "Set to reactants when close"
            for i in (0, 1):
                c[i] = 0 if c[i] < 1e-6 * c_i[i] else c[i]
        return [-(ka + kb) * c[0] * c[1],
                -(ka + kb) * c[0] * c[1] - kc * c[1] * c[2] - kd * c[1] * c[3],
                ka * c[0] * c[1] - kc * c[1] * c[2],
                kb * c[0] * c[1] - kd * c[1] * c[3],
                kc * c[1] * c[2] + kd * c[1] * c[3]]  # fmt: skip

    return solve_ivp(f, [0, tau], c_i, **(TIGHT if tight else {})).y[:, -1]


def test_snar_reproduced() -> None:
    net = load_network("summit_snar")
    cn = net.compile()
    rc = net.meta["rate_constants"]
    designs = list(product((0.5, 1.0, 2.0), (1.0, 2.5, 5.0), (0.1, 0.3, 0.5), (30, 70, 120)))
    c0 = np.array([sm.snar_initial(c, eq) for _, eq, c, _ in designs])
    k = np.array([cn.k_vector(sm.snar_rate_constants(t, rc)) for *_, t in designs])
    tau = np.array([d[0] for d in designs])
    out = np.asarray(solve_network(cn, c0, k, tau, c_ref=0.5))[:, -1, :]
    tight = np.array([_snar_reference(*d, rc, True) for d in designs])
    summit = np.array([_snar_reference(*d, rc, False) for d in designs])
    for j in (2, 3, 4):  # ortho, para and bis products against the converged solution
        rel = np.abs(out[:, j] - tight[:, j]) / np.abs(tight[:, j])
        assert rel.max() < 1e-4, (j, rel.max())
    # Against Summit's own numbers where they are resolved: solve_ivp's default atol is 1e-6 M,
    # so below 100 x atol = 1e-4 M Summit's absolute tolerance alone allows > 1% error.
    for j in (2, 3):
        present = tight[:, j] > 100 * 1e-6
        rel = np.abs(out[present, j] - summit[present, j]) / summit[present, j]
        assert rel.max() < 0.01, (j, rel.max())


def _mit_reference(
    case: int, conc_cat: float, t: float, cat: int, temp: float, tight: bool
) -> np.ndarray:
    k = sm.mit_rate_constants(case, cat, temp)
    s = np.sqrt(conc_cat)
    k_r, k_s1, k_s2 = s * k["k_r"], s * k["k_s1"], s * k["k_s2"]

    def f(_t: float, c: np.ndarray) -> list[float]:
        return [-k_r * c[0] * c[1],
                -k_r * c[0] * c[1] - k_s1 * c[1] - k_s2 * c[1] * c[3],
                0.0,
                k_r * c[0] * c[1] - k_s2 * c[1] * c[3],
                k_s1 * c[1],
                k_s2 * c[1] * c[3]]  # fmt: skip

    return solve_ivp(f, [0, t], sm.mit_initial(conc_cat), **(TIGHT if tight else {})).y[:, -1]


@pytest.mark.parametrize("case", [1, 2, 3, 4, 5])
def test_mit_case_reproduced(case: int) -> None:
    cn = load_network(f"summit_mit_case{case}").compile()
    designs = list(
        product((0.835e-3, 2.5e-3, 4.175e-3), (60.0, 600.0), (0, 3, 7), (30.0, 85.0, 110.0))
    )
    c0 = np.array([sm.mit_initial(c) for c, *_ in designs])
    k = np.array(
        [cn.k_vector(sm.mit_rate_constants(case, cat, temp)) for _, _, cat, temp in designs]
    )
    t = np.array([d[1] for d in designs])
    out = np.asarray(solve_network(cn, c0, k, t, c_ref=0.25))[:, -1, :]
    y = out[:, 3] / 0.167  # Summit's objective: yield of R
    for tight, tol in ((False, 0.01), (True, 1e-4)):
        ref = np.array([_mit_reference(case, *d, tight) for d in designs])[:, 3] / 0.167
        rel = np.abs(y - ref) / np.maximum(np.abs(ref), 1e-12)
        assert rel.max() < tol, (case, tight, rel.max())
