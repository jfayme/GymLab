"""The parameters of one world: one draw of the kinetic model (Sections 5.2, 6.1, 6.3).

For the reduced-form catalysis world (T1, core cycle) the processes are ``cat``, ``side`` and
``dec``. Each has an LFER over the configured descriptors. Rate constants are pseudo-first
order, k′ = k · C(0) / K_S in h⁻¹, as Appendix A parameterises α_cat. A steric gate multiplies
k′_cat, and per-level and per-pair random effects enter ln k′_cat (Section 6.3). The
measurement model has heteroscedastic noise σ = σ_abs + σ_rel · μ, a detection limit ℓ and a
failure rate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from gymlab.kinetics.rates import LFER


@dataclass(frozen=True)
class GateParams:
    descriptor: str  # "factor.descriptor"
    theta: float
    width: float
    sign: float
    targets: tuple[str, ...] = ("cat",)


@dataclass(frozen=True)
class NoiseParams:
    sigma_abs: float  # yield %, absolute
    sigma_rel: float  # fraction of the true yield
    lod: float = 1.0  # detection limit, yield %
    p_fail: float = 0.02  # failed runs at dial 0 (Section 9.1)


@dataclass(frozen=True)
class WorldParams:
    processes: tuple[str, ...]
    lfer: LFER  # alpha (P,), beta (P, M), gamma (P, Q), order (P,), energy (P,)
    pairs: np.ndarray  # (Q, 2) descriptor-index pairs for gamma
    gate: GateParams | None
    level_effects: dict[str, np.ndarray] = field(default_factory=dict)  # factor -> (L, P)
    pair_effects: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)  # (La, Lb, P)
    noise: NoiseParams = NoiseParams(sigma_abs=1.0, sigma_rel=0.05)
    t_ref_c: float = 105.0
    c_ref: float = 0.1
    time_h: float = 24.0

    def process_index(self, name: str) -> int:
        return self.processes.index(name)
