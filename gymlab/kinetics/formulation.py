"""The formulation world's rate law (EXECUTION_PLAN.md, Sections 5.1 (T6) and 8.3; P2.3).

Written once for both backends (``xp`` = jax.numpy or pytensor.tensor, with that backend's
stop-gradient), so the worlds and the PyMC model evaluate the same equations:

    pH        charge balance over Na⁺ (from NaOH and sodium disilicate), the cysteine and
              silicic-acid systems and water (kinetics.latent, P2.1); bisection under a
              stop-gradient, then one Newton step for exact implicit gradients in the pKa values
    Q_eff     = C_cys · (ω (1 − α_≥2) + α_≥2)       active donor (speciation; D-042)
    q         = Q_eff / (Q_eff + K_Q)               donor saturation (T6: k_q Q/(k_q Q + k₀))
    share     = 1 − 10^(−a · c_P10)                 light absorbed by P10 (inner filter: dial)
    H₂        = H_base · (share · q) / (share · q)_baseline · exp(Σ θ_ij z_i z_j) · e^{δ_SC}

so H_base is the H₂ of the baseline formulation (5 mg P10 in 5 mL with the baseline controls'
L-cysteine, nothing else), the quantity the literature reports (D-041).
"""

from __future__ import annotations

from typing import Any

import numpy as np

LN10 = float(np.log(10.0))
BISECTIONS = 60
PH_LO, PH_HI = -2.0, 16.0


def fractions(h_log: Any, pkas: list[Any], xp: Any) -> list[Any]:
    """α_j (j = 0 … n protons lost) from ln h, as a list of arrays (stable log-sum-exp)."""
    n = len(pkas)
    logs = []
    cum = 0.0
    for j in range(n + 1):
        if j:
            cum = cum - pkas[j - 1] * LN10
        logs.append(cum + (n - j) * h_log)
    m = logs[0]
    for x in logs[1:]:
        m = xp.maximum(m, x)
    w = [xp.exp(x - m) for x in logs]
    tot = w[0]
    for x in w[1:]:
        tot = tot + x
    return [x / tot for x in w]


def balance(ph: Any, cations: Any, systems: list[tuple[Any, list[Any], int]], xp: Any,
            pkw: float = 14.0) -> Any:  # fmt: skip
    """Charge balance at pH; ``systems``: (total M, [pKa…], charge of the protonated form)."""
    h_log = -ph * LN10
    out = cations + xp.exp(h_log) - xp.exp((ph - pkw) * LN10)
    for total, pkas, z0 in systems:
        al = fractions(h_log, pkas, xp)
        out = out + total * sum((z0 - j) * a for j, a in enumerate(al))
    return out


def solve_ph(cations: Any, systems: list[tuple[Any, list[Any], int]], xp: Any,
             stop_gradient: Any, pkw: float = 14.0) -> Any:  # fmt: skip
    """pH per design: bisection on [−2, 16] without gradients, then one Newton step whose
    gradient is the implicit derivative −(∂f/∂θ)/(∂f/∂pH)."""
    c_sg = stop_gradient(cations)
    sys_sg = [(stop_gradient(t), [stop_gradient(p) for p in pk], z) for t, pk, z in systems]
    lo = c_sg * 0.0 + PH_LO
    hi = c_sg * 0.0 + PH_HI
    for _ in range(BISECTIONS):
        mid = 0.5 * (lo + hi)
        pos = balance(mid, c_sg, sys_sg, xp, pkw) > 0.0
        lo = xp.where(pos, mid, lo)
        hi = xp.where(pos, hi, mid)
    ph0 = stop_gradient(0.5 * (lo + hi))
    eps = 1e-5
    slope = stop_gradient((balance(ph0 + eps, c_sg, sys_sg, xp, pkw)
                           - balance(ph0 - eps, c_sg, sys_sg, xp, pkw)) / (2 * eps))  # fmt: skip
    return ph0 - balance(ph0, cations, systems, xp, pkw) / slope


def donor_activity(c_cys: Any, ph: Any, pkas: list[Any], omega: Any, xp: Any) -> Any:
    al = fractions(-ph * LN10, pkas, xp)
    past2 = al[2] + al[3] if len(al) > 3 else al[2]
    return c_cys * (omega * (1.0 - past2) + past2)


def relative_rate(c: dict[str, Any], p: dict[str, Any], xp: Any, stop_gradient: Any) -> Any:
    """share · q for vial concentrations ``c`` (keys as data.hypbo.vial_concentrations) and
    parameters ``p``: pka_cys (3), pka_si (2), omega, K_Q (M), a_p10 (per g/L)."""
    na = c["naoh_M"] + 2.0 * c["sodium_silicate_M"]
    systems = [(c["l_cysteine_M"], list(p["pka_cys"]), 1),
               (2.0 * c["sodium_silicate_M"], list(p["pka_si"]), 0)]  # fmt: skip
    ph = solve_ph(na, systems, xp, stop_gradient)
    q_eff = donor_activity(c["l_cysteine_M"], ph, list(p["pka_cys"]), p["omega"], xp)
    q = q_eff / (q_eff + p["K_Q"])
    share = -xp.expm1(-LN10 * p["a_p10"] * c["p10_gL"])
    return share * q, ph
