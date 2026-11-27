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
    # the two noise parameters of ``form`` (calibrate/noise.py): affine (σ_abs in yield %, σ_rel
    # a fraction of the true yield) or bounded (σ_tot in yield %, the end share w; D-075)
    sigma_abs: float
    sigma_rel: float
    lod: float = 1.0  # detection limit, yield %
    p_fail: float = 0.02  # failed runs at dial 0 (Section 9.1)
    y_max: float = 100.0  # upper end of the reported range (measurement.range, D-056)
    # Noise dial (Section 9.1, D-067). All off at dial 0, where measurement is unchanged.
    t_df: float | None = None  # Student-t degrees of freedom of the relative error (dial > 0)
    round_sd: float = 0.0  # sd of a per-round offset, yield %
    drift_sd: float = 0.0  # step sd of a random walk across rounds, yield %
    process_sd: float = 0.0  # sd of a per-run shift of each ln k′ before integration
    ceiling: float | None = None  # detector ceiling, yield % (dial > 0.5)
    form: str = "affine"  # "bounded" from version 3 (D-075)

    def sd(self, mu: np.ndarray) -> np.ndarray:
        """Noise sd at the true yields ``mu`` (dial 0)."""
        from gymlab.calibrate.noise import sd

        out: np.ndarray = sd(mu, self.sigma_abs, self.sigma_rel, self.form, self.y_max)
        return out


@dataclass(frozen=True)
class RoughField:
    """Roughness dial (Section 9.1, D-067): a seeded Matérn-3/2 field over standardised
    descriptors and conditions, as random Fourier features, added to ln k′ of some processes.

        f_j(x) = amp_j · √(2/K) · Σ_k w_kj · cos(ω_k · (x − centre)/scale + b_k)
    """

    omega: np.ndarray  # (K, D_in) frequencies (two length scales mixed)
    phase: np.ndarray  # (K,)
    weight: np.ndarray  # (K, P) standard-normal weights, one column per process
    amp: np.ndarray  # (P,) amplitude on ln k′ per process (0 where the field does not act)
    centre: np.ndarray  # (D_in,) input centring over the candidate pool
    scale: np.ndarray  # (D_in,) input scaling


@dataclass(frozen=True)
class ParallelPathway:
    """Hidden-phenomenon dial, operator "parallel pathway" (Sections 9.1-9.2, D-067): a second
    productive route with its own descriptor slopes, which the steric gate does not act on."""

    delta_alpha: float  # ln of the pathway's rate relative to turnover at the design centre
    beta: np.ndarray  # (M,) slopes over the descriptors, |β| ≤ 1.5


@dataclass(frozen=True)
class SubstrateShift:
    """The substrate dial's invented layer (D-072): a constant shift of ln k′ per process, and
    a coupling to one descriptor (the catalyst's first) per process."""

    delta: np.ndarray  # (P,)
    coupling_ref: str | None  # "factor.descriptor", or None
    coupling: np.ndarray  # (P,)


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
    roughness: RoughField | None = None  # roughness dial (D-067)
    parallel: ParallelPathway | None = None  # hidden-phenomenon dial (D-067)
    substrate: SubstrateShift | None = None  # substrate dial, invented layer (D-072)
    # scale (τ) of each structured residual, keyed by factor or "a×b": a new level (a kraken
    # ligand swapped in, D-070) draws its own effect at this scale
    residual_tau: dict[str, float] = field(default_factory=dict)
    # version 3 (D-075): Student-t degrees of freedom of a factor's correction (change 3), and a
    # Gaussian-process part over its descriptors (change 6a): (η, ℓ) and its values per level
    residual_nu: dict[str, float] = field(default_factory=dict)
    residual_gp: dict[str, tuple[float, float]] = field(default_factory=dict)
    residual_gp_f: dict[str, np.ndarray] = field(default_factory=dict)

    def process_index(self, name: str) -> int:
        return self.processes.index(name)
