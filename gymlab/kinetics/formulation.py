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


def donor_activity(c_donor: Any, ph: Any, pkas: list[Any], omega: Any, xp: Any,
                   active_from: int) -> Any:  # fmt: skip
    """Active donor: the forms past ``active_from`` deprotonations at full activity, the
    others at relative activity ω (D-042)."""
    al = fractions(-ph * LN10, pkas, xp)
    active = al[active_from]
    for a in al[active_from + 1 :]:
        active = active + a
    return c_donor * (omega * (1.0 - active) + active)


def parameter_names(roles: dict[str, Any]) -> list[str]:
    """The rate law's parameters for these roles (the pKa vectors, ω, K_Q, the absorbance)."""
    return ([s["parameter"] for s in roles["acid_systems"].values()]
            + ["omega", "K_Q", roles["absorber"]["parameter"]])  # fmt: skip


def concentration_keys(roles: dict[str, Any]) -> list[str]:
    keys = [roles["absorber"]["concentration"], roles["donor"]["concentration"]]
    keys += [s["concentration"] for s in roles["acid_systems"].values()]
    keys += [ion["concentration"] for ion in roles["strong_cations"]]
    return list(dict.fromkeys(keys))


def relative_rate(c: dict[str, Any], p: dict[str, Any], xp: Any, stop_gradient: Any,
                  roles: dict[str, Any]) -> Any:  # fmt: skip
    """share · q for vial concentrations ``c`` and parameters ``p``, with the components' roles
    from the priors file's ``t6`` block (D-056): the strong cations and acid–base systems of the
    charge balance, the donor and which of its forms are active, and the light absorber."""
    ions = roles["strong_cations"]
    cations = float(ions[0]["charge"]) * c[ions[0]["concentration"]]
    for ion in ions[1:]:
        cations = cations + float(ion["charge"]) * c[ion["concentration"]]
    systems = [(float(s["multiplicity"]) * c[s["concentration"]], list(p[s["parameter"]]),
                int(s["charge_protonated"])) for s in roles["acid_systems"].values()]  # fmt: skip
    ph = solve_ph(cations, systems, xp, stop_gradient)
    d = roles["donor"]
    d_sys = roles["acid_systems"][d["system"]]
    q_eff = donor_activity(c[d["concentration"]], ph, list(p[d_sys["parameter"]]), p["omega"],
                           xp, int(d["active_from"]))  # fmt: skip
    q = q_eff / (q_eff + p["K_Q"])
    ab = roles["absorber"]
    share = -xp.expm1(-LN10 * p[ab["parameter"]] * c[ab["concentration"]])
    return share * q, ph
