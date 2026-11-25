"""Cycle templates as elementary networks, with their quasi-steady-state (QSS) rate laws.

EXECUTION_PLAN.md, Sections 5.1 and 5.7. Each template is a predefined mass-action network,
and its QSS rate law is the fast path. A test checks the two agree where the approximation
holds, with catalyst ≪ substrate (Section 5.6, test 3).

- T1: one substrate (Michaelis–Menten): C + S ⇌ CS → C + P, with the side reaction
  CS → C + X through the same intermediate.
- T2: two substrates, ordered: C + A ⇌ CA, CA + B ⇌ CAB → C + P.
- T6: photocatalytic: PC → PC* (absorption), PC* → PC (decay), PC* + Q → PC⁻ + Q⁺
  (quenching), PC⁻ → PC + ½ H₂ (fast).
- T3 (off-cycle dimer) enters only as the closed-form free-catalyst concentration.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from gymlab.kinetics.network import Network, Reaction


def t1_network(side: bool = True, deactivation: bool = False) -> Network:
    reactions = [
        Reaction("bind", {"C": 1, "S": 1}, {"CS": 1}, k="k_on", reverse="k_off"),
        Reaction("turnover", {"CS": 1}, {"C": 1, "P": 1}, k="k2"),
    ]
    if side:
        reactions.append(Reaction("side", {"CS": 1}, {"C": 1, "X": 1}, k="k2_side"))
    if deactivation:
        reactions.append(Reaction("death", {"C": 1}, {"D": 1}, k="k_dec"))
    return Network("T1", ("S", "C", "CS", "P", "X", "D"), tuple(reactions),
                   source="EXECUTION_PLAN.md Section 5.1, template T1")  # fmt: skip


def t1_qss_constants(k_on: float, k_off: float, k2: float, k2_side: float) -> dict[str, float]:
    """K_S = (k_off + k2 + k2_side) / k_on, with k_cat = k2 and k_side = k2_side."""
    return {"k_cat": k2, "k_side": k2_side, "K_S": (k_off + k2 + k2_side) / k_on}


def t1_qss_rate(c_tot: Any, s: Any, k_cat: Any, K_S: Any, phi: Any = 1.0) -> Any:
    """r_P = k_cat · C · S / (K_S · Φ + S)."""
    return k_cat * c_tot * s / (K_S * phi + s)


def t2_network() -> Network:
    reactions = (
        Reaction("bind_a", {"C": 1, "A": 1}, {"CA": 1}, k="k1", reverse="k_1"),
        Reaction("bind_b", {"CA": 1, "B": 1}, {"CAB": 1}, k="k2", reverse="k_2"),
        Reaction("turnover", {"CAB": 1}, {"C": 1, "P": 1}, k="k3"),
    )
    source = "EXECUTION_PLAN.md Section 5.1, template T2 (ordered bi uni)"
    return Network("T2", ("A", "B", "C", "CA", "CAB", "P"), reactions, source=source)


def t2_qss_constants(k1: float, k_1: float, k2: float, k_2: float, k3: float) -> dict[str, float]:
    """Steady state of the ordered mechanism: k_cat = k3, K_A = k3/k1, K_B = (k_2 + k3)/k2,
    K_iA = k_1/k1."""
    return {"k_cat": k3, "K_A": k3 / k1, "K_B": (k_2 + k3) / k2, "K_iA": k_1 / k1}


def t2_qss_rate(
    c_tot: Any,
    a: Any,
    b: Any,
    k_cat: Any,
    K_iA: Any,
    K_A: Any,
    K_B: Any,
    phi: Any = 1.0,
) -> Any:
    """r_P = k_cat · C · A · B / (K_iA · K_B · Φ + K_B · A + K_A · B + A · B)."""
    return k_cat * c_tot * a * b / (K_iA * K_B * phi + K_B * a + K_A * b + a * b)


def t6_network() -> Network:
    reactions = (
        Reaction("absorb", {"PC": 1}, {"PCs": 1}, k="k_abs"),
        Reaction("decay", {"PCs": 1}, {"PC": 1}, k="k0"),
        Reaction("quench", {"PCs": 1, "Q": 1}, {"PCr": 1, "Qox": 1}, k="k_q"),
        Reaction("evolve", {"PCr": 1}, {"PC": 1, "H2": 0.5}, k="k_h"),
    )
    return Network("T6", ("PC", "PCs", "Q", "Qox", "PCr", "H2"), reactions,
                   source="EXECUTION_PLAN.md Section 5.1, template T6")  # fmt: skip


def t6_qss_rate(
    i_abs: Any, q_eff: Any, k_q: Any, k0: Any, phi_q: float = 0.5, h_disp: Any = 1.0
) -> Any:
    """r_H2 = Φ_q · I_abs,PC · k_q·Q_eff / (k_q·Q_eff + k0) · h_disp.

    In the network above, I_abs,PC = k_abs · [PC] (photons absorbed by P10 per volume and
    time), and Φ_q = ½ (two electrons per H₂).
    """
    return phi_q * i_abs * k_q * q_eff / (k_q * q_eff + k0) * h_disp


def dimer_free_catalyst(c_tot: Any, K_D: Any) -> Any:
    """T3: free catalyst with 2 C ⇌ C₂ (K_D): C + 2 C²/K_D = C_tot, so
    C = K_D (−1 + √(1 + 8 C_tot / K_D)) / 4. A numerically stable form is used."""
    return 2.0 * c_tot / (1.0 + jnp.sqrt(1.0 + 8.0 * c_tot / K_D))
