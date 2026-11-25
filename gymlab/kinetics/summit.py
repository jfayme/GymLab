"""Summit's kinetic benchmarks as engine cross-checks (P1.1; plan R19).

Ported from Summit (Felton, Rittig and Lapkin, Chemistry-Methods 2021, 1, 116;
github.com/sustainable-processes/summit, MIT licence, commit 1de682d): the rate-constant
formulas of ``benchmarks/snar.py`` and ``benchmarks/MIT/MIT_kin_case{1..5}.py``. The reaction
networks are in ``kinetics/library/summit_*.yaml``.

Summit converts temperature with 273.71 K, not 273.15 K. The cross-check keeps that offset,
so that the comparison tests the network compiler and the solver rather than a units change.
"""

from __future__ import annotations

import numpy as np

R_KJ = 8.314 / 1000  # kJ / (K mol), as Summit
SUMMIT_KELVIN = 273.71

# MIT cases: pre-exponential factors, activation energies (kJ/mol), and the extra activation
# energy of each of the eight catalysts.
A_R, A_S1, A_S2 = 3.1e7, 1e12, 3.1e5
E_R, E_S1, E_S2 = 55.0, 100.0, 50.0
E_EXTRA = {
    1: [0, 0.3, 0.3, 0.7, 0.7, 2.2, 3.8, 7.3],
    2: [0, 0, 0.3, 0.7, 0.7, 2.2, 3.8, 7.3],
    3: [0, 0.3, 0.3, 0.7, 0.7, 2.2, 3.8, 7.3],
    4: [0, 0.3, 0.3, 0.7, 0.7, 2.2, 3.8, 7.3],
    5: [-5.0, 0.3, 0.3, 0.7, 0.7, 2.2, 3.8, 7.3],
}
SIDE_REACTIONS = {1: (False, False), 2: (False, False), 3: (True, False),
                  4: (False, True), 5: (False, False)}  # fmt: skip


def snar_rate_constants(
    temperature_c: float, params: dict[str, dict[str, float]]
) -> dict[str, float]:
    """k = 0.6 k_ref exp(-Ea/R (1/T - 1/T_ref)), T_ref = 90 °C, in M⁻¹ min⁻¹ (Summit snar.py)."""
    t = temperature_c + SUMMIT_KELVIN
    t_ref = 90 + SUMMIT_KELVIN
    return {
        name: 0.6 * p["k_ref"] * float(np.exp(-p["Ea_kJmol"] / R_KJ * (1 / t - 1 / t_ref)))
        for name, p in params.items()
    }


def mit_rate_constants(case: int, cat_index: int, temperature_c: float) -> dict[str, float]:
    """Rate constants without the √[cat] factor, which the network carries as an order of 0.5."""
    t = temperature_c + SUMMIT_KELVIN
    e_extra = list(E_EXTRA[case])
    if case == 5 and t >= 80 + SUMMIT_KELVIN:  # catalyst 0 loses activity above 80 °C
        e_extra[0] = -5.0 + 0.3 * (t - 80 - SUMMIT_KELVIN)
    s1_on, s2_on = SIDE_REACTIONS[case]
    return {
        "k_r": A_R * float(np.exp(-(E_R + e_extra[cat_index]) / (R_KJ * t))),
        "k_s1": A_S1 * float(np.exp(-E_S1 / (R_KJ * t))) if s1_on else 0.0,
        "k_s2": A_S2 * float(np.exp(-E_S2 / (R_KJ * t))) if s2_on else 0.0,
    }


def snar_initial(conc_dfnb: float, equiv_pldn: float) -> np.ndarray:
    """[dfnb, pldn, ortho, para, bis] at the reactor inlet (Summit snar.py)."""
    return np.array([conc_dfnb, equiv_pldn * conc_dfnb, 0.0, 0.0, 0.0])


def mit_initial(conc_cat: float) -> np.ndarray:
    """[a, b, cat, r, s1, s2] at t = 0: A 0.167 M, B 0.250 M (Summit MIT cases)."""
    return np.array([0.167, 0.250, conc_cat, 0.0, 0.0, 0.0])
