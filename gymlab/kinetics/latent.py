"""Latent states of the formulation world (EXECUTION_PLAN.md, Section 8.3; P2.1).

Computed per design and never shown to the agent:

- **pH** from a charge balance over strong ions and polyprotic acid–base systems, solved
  numerically. For an acid system with total concentration C, dissociation constants
  Ka₁ … Ka_n and charge z₀ of its fully protonated form, the fraction in the form that has lost
  j protons is α_j = Π_{i≤j} Ka_i h^{n−j} / Σ_k Π_{i≤k} Ka_i h^{n−k}, with charge z₀ − j. The
  balance

      Σ strong cations − Σ strong anions + h − Kw/h + Σ_systems C Σ_j (z₀ − j) α_j = 0

  is strictly decreasing in pH, so it has one root, found by bisection on pH ∈ [−2, 16]
  (60 halvings, error below 1e-16 pH units) and vectorised over designs.
- **Ionic strength** I = ½ Σ c_i z_i², over the strong ions and every acid–base species at the
  solved pH.
- **Light share absorbed by each component** (inner filter), from Beer–Lambert absorbances
  A_j = ε_j c_j l: component j absorbs (A_j / A_tot)(1 − 10^(−A_tot)) of the incident light.

Concentrations are in mol/L; pKa values at 25 °C; Kw = 10⁻¹⁴ (pKw 14.00 at 25 °C).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

PKW = 14.0
BISECTIONS = 60
PH_BOUNDS = (-2.0, 16.0)


@dataclass(frozen=True)
class AcidSystem:
    """A polyprotic acid–base system: pKa values (ascending) and the charge of its fully
    protonated form (cysteine: +1 for the cation H₃Cys⁺; silicic acid: 0 for H₄SiO₄)."""

    name: str
    pka: tuple[float, ...]
    charge_protonated: int

    def fractions(self, h: np.ndarray) -> np.ndarray:
        """α_j for j = 0 … n protons lost, shape (..., n + 1); h = [H⁺] in mol/L."""
        h = np.asarray(h, dtype=float)[..., None]
        n = len(self.pka)
        log_ka_cum = np.concatenate([[0.0], -np.cumsum(self.pka)]) * np.log(10.0)  # ln Π Ka
        j = np.arange(n + 1)
        log_terms = log_ka_cum + (n - j) * np.log(h)
        log_terms -= log_terms.max(axis=-1, keepdims=True)
        w = np.exp(log_terms)
        return np.asarray(w / w.sum(axis=-1, keepdims=True))

    def charges(self) -> np.ndarray:
        return self.charge_protonated - np.arange(len(self.pka) + 1)


def _balance(
    ph: np.ndarray,
    cations: np.ndarray,
    anions: np.ndarray,
    systems: Sequence[AcidSystem],
    totals: Sequence[np.ndarray],
) -> np.ndarray:
    h = 10.0 ** (-ph)
    out = cations - anions + h - 10.0 ** (-PKW) / h
    for sys, c in zip(systems, totals, strict=True):
        out = out + c * (sys.fractions(h) @ sys.charges())
    return np.asarray(out)


def solve_ph(
    strong_cations: np.ndarray,
    strong_anions: np.ndarray,
    systems: Sequence[AcidSystem] = (),
    totals: Sequence[np.ndarray] = (),
) -> np.ndarray:
    """pH per design. ``strong_cations``/``anions``: total charge concentration (mol/L) of
    ions that take no part in acid–base equilibria (Na⁺, Cl⁻); ``totals``: each system's
    total concentration (mol/L), aligned with ``systems``."""
    cat = np.asarray(strong_cations, dtype=float)
    an = np.asarray(strong_anions, dtype=float)
    shape = np.broadcast(cat, an, *[np.asarray(t) for t in totals]).shape
    lo = np.full(shape, PH_BOUNDS[0])
    hi = np.full(shape, PH_BOUNDS[1])
    tot = [np.asarray(t, dtype=float) for t in totals]
    for _ in range(BISECTIONS):
        mid = 0.5 * (lo + hi)
        f = _balance(mid, cat, an, systems, tot)
        lo = np.where(f > 0.0, mid, lo)  # balance > 0: too acidic, root at higher pH
        hi = np.where(f > 0.0, hi, mid)
    return np.asarray(0.5 * (lo + hi))


def ionic_strength(ph: np.ndarray, strong: Sequence[tuple[np.ndarray, int]],
                   systems: Sequence[AcidSystem] = (),
                   totals: Sequence[np.ndarray] = ()) -> np.ndarray:  # fmt: skip
    """I = ½ Σ c z² (mol/L). ``strong``: (concentration, charge) of each strong ion."""
    h = 10.0 ** (-np.asarray(ph, dtype=float))
    total = h + 10.0 ** (-PKW) / h
    for c, z in strong:
        total = total + np.asarray(c, dtype=float) * z * z
    for sys, c in zip(systems, totals, strict=True):
        total = total + np.asarray(c, dtype=float) * (sys.fractions(h) @ sys.charges() ** 2)
    return np.asarray(0.5 * total)


def light_shares(absorbance: np.ndarray) -> np.ndarray:
    """Share of the incident light absorbed by each component: (..., K) absorbances (base 10,
    over the path length) -> (..., K) shares, summing to 1 − 10^(−A_tot)."""
    a = np.clip(np.asarray(absorbance, dtype=float), 0.0, None)
    tot = a.sum(axis=-1, keepdims=True)
    absorbed = -np.expm1(-np.log(10.0) * tot)
    safe = np.where(tot > 0.0, tot, 1.0)
    return np.where(tot > 0.0, a / safe * absorbed, 0.0)
