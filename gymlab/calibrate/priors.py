"""Priors of the reduced-form catalysis model (Section 6.4; Appendix A).

Read from ``configs/priors/<chemistry>.yaml``. Each prior carries its rationale. The same
specification feeds the world sampler (prior draws, before calibration), the prior
predictive check and the PyMC model (P1.4).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from gymlab.config.loader import read_yaml

ROOT = Path(__file__).resolve().parents[2]
PRIORS = ROOT / "configs" / "priors"
PROCESSES = ("cat", "side", "dec")


@dataclass(frozen=True)
class PriorSpec:
    raw: dict[str, Any]

    @property
    def t_rxn_h(self) -> float:
        return float(self.raw["t_rxn_h"])

    def alpha(self, process: str) -> dict[str, Any]:
        return dict(self.raw["alpha"][process])

    @property
    def beta_sd(self) -> float:
        return float(self.raw["beta"]["sd"])

    def order(self, process: str) -> tuple[float, float]:
        p = self.raw["order"][process]
        return float(p["mu"]), float(p["sd"])

    def energy(self, process: str) -> tuple[float, float]:
        p = self.raw["energy"][process]
        return float(p["mu"]), float(p["sd"])

    @property
    def energy_bounds(self) -> tuple[float, float]:
        lo, hi = self.raw["energy"]["bounds"]
        return float(lo), float(hi)

    @property
    def gate_theta(self) -> tuple[float, float]:
        g = self.raw["gate"]["theta"]
        return float(g["mu"]), float(g["sd"])

    @property
    def gate_width(self) -> tuple[float, float]:
        g = self.raw["gate"]["width"]
        return float(g["offset"]), float(g["halfnormal_sd"])

    @property
    def tau_sd(self) -> float:
        return float(self.raw["random_effects"]["tau_halfnormal_sd"])

    @property
    def noise(self) -> dict[str, float]:
        n = self.raw["noise"]
        return {
            k: float(n[k]) for k in ("sigma_abs_halfnormal_sd", "sigma_rel_halfnormal_sd", "lod")
        }


def load_priors(chemistry: str, directory: Path = PRIORS) -> PriorSpec:
    raw = read_yaml(directory / f"{chemistry}.yaml")
    if raw.get("chemistry") != chemistry:
        raise ValueError(f"priors file is for {raw.get('chemistry')!r}, not {chemistry!r}")
    for section in ("alpha", "beta", "order", "energy", "gate", "random_effects", "noise"):
        if section not in raw:
            raise ValueError(f"priors for {chemistry}: missing section {section!r}")
    return PriorSpec(raw)


def truncated_normal(rng: np.random.Generator, mu: float, sd: float, lo: float, hi: float) -> float:
    """Rejection sampling; fine for the mild truncation used here."""
    for _ in range(10_000):
        x = rng.normal(mu, sd)
        if lo <= x <= hi:
            return float(x)
    raise RuntimeError("truncated normal: acceptance too low")
