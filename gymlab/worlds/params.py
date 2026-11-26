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
    y_max: float = 100.0  # upper end of the reported range (measurement.range, D-056)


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
    # Model family: "t1_reduced" (closed form, Section 5.4) or "t2_ode" (T2 cycle with
    # activation and deactivation modules, solved as an ODE; the toy configuration).
    family: str = "t1_reduced"
    binding: dict[str, float] = field(default_factory=dict)  # T2: K_iA, K_A, K_B (M)
    a0_m: float | None = None  # T2: initial limiting substrate (M), from the fixed conditions
    b_equiv: float | None = None  # T2: equivalents of the second substrate (D-056)
    # Structural options of the reduced form (P1.6; kinetics.reduced.structured_yield)
    kappa0: float | None = None  # S0/K_P at c_ref (product inhibition), None = off
    off_cycle: tuple[str, float, tuple[float, ...]] | None = None  # (component, α_off, β_off)
    template: str = "T1"  # closed-form template: "T1" or "T2"
    extra_gates: tuple[GateParams, ...] = ()  # gates proposed by the cliff screen (AND logic)
    ln_k_act: float | None = None  # ln k_act (h⁻¹), precatalyst activation (P1.12)
    ln_k_dec2_c0: float | None = None  # ln(k_dec2 · C0) (h⁻¹) at the reference loading
    loading_ref: float = 1.0  # mol%: k' scales with loading / loading_ref when loading varies

    def process_index(self, name: str) -> int:
        return self.processes.index(name)
