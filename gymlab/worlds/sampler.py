"""World construction: from a parameter draw (a posterior draw, or a prior draw before any fit).

``sample_prior_params`` draws the reduced-form catalysis model from the priors file and the
configuration: descriptor signs from ``signs``, the gate from the threshold operator, and the
random effects from the structured-residual operator. Matching terms (γ) stay at zero unless
their operator is ``on``. Under ``infer`` they are a structure choice made in calibration
(Section 6.5), not part of a prior world.

Every draw is seeded. The same (configuration, priors, seed) always gives the same parameters.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from gymlab.calibrate.priors import (
    PriorSpec,
    detection_limit,
    load_priors,
    process_descriptors,
    reaction_time_h,
    t2_amounts,
    truncated_normal,
)
from gymlab.config import ChemistryConfig
from gymlab.descriptors.lookup import level_descriptors
from gymlab.kinetics.rates import LFER
from gymlab.worlds.design import DesignEncoder, component_levels, numeric_levels
from gymlab.worlds.params import GateParams, NoiseParams, WorldParams
from gymlab.worlds.world import World


def shields_encoder(config: ChemistryConfig) -> DesignEncoder:
    return DesignEncoder(config, level_descriptors(config))


def _sign_of(config: ChemistryConfig, process: str, ref: str) -> float | None:
    s = config.signs.get(f"{process}:{ref}")
    return None if s is None else (1.0 if s.sign == "+" else -1.0)


def sample_prior_params(
    config: ChemistryConfig, encoder: DesignEncoder, seed: int, priors: PriorSpec | None = None
) -> WorldParams:
    pr = priors or load_priors(config.chemistry)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0xA11CE]))
    refs = encoder.descriptor_names
    processes = tuple(config.processes)
    alpha: dict[str, float] = {}
    for p in processes:
        spec = pr.alpha(p)
        base = alpha[spec["relative_to"]] + spec["offset"] if "relative_to" in spec else spec["mu"]
        alpha[p] = float(rng.normal(base, spec["sd"]))
    beta = np.zeros((len(processes), len(refs)))
    for i, p in enumerate(processes):
        for j, ref in enumerate(refs):
            sign = _sign_of(config, p, ref)
            draw = rng.normal(0.0, pr.beta_sd)
            beta[i, j] = abs(draw) * sign if sign is not None else draw
    side_delta = pr.raw["beta"].get("side_delta_sd")
    if side_delta is not None:  # β_side ~ Normal(β_cat, δ), as the PyMC model (D-034)
        side, cat_i = processes.index("side"), processes.index("cat")
        beta[side] = beta[cat_i] + rng.normal(0.0, float(side_delta), size=len(refs))
    for proc, keep in process_descriptors(config, pr.raw["beta"], refs).items():
        for m, ref in enumerate(refs):
            if ref not in keep:
                beta[processes.index(proc), m] = 0.0
    order = (np.array([rng.normal(*pr.order(p)) for p in processes]) if pr.has_order
             else np.zeros(len(processes)))  # fmt: skip
    lo, hi = pr.energy_bounds
    energy = np.array([truncated_normal(rng, *pr.energy(p), lo, hi) for p in processes])

    gate = None
    thr = config.operators.get("threshold")
    if thr is not None and thr.mode == "on" and isinstance(thr.on, str):
        offset, sd = pr.gate_width
        gate = GateParams(
            descriptor=thr.on,
            theta=float(rng.normal(*pr.gate_theta)),
            width=float(offset + abs(rng.normal(0.0, sd))),
            sign=-1.0 if thr.sign == "-" else 1.0,
            targets=(thr.target or "cat",),
        )

    level_effects: dict[str, np.ndarray] = {}
    pair_effects: dict[tuple[str, str], np.ndarray] = {}
    taus: dict[str, float] = {}
    sr = config.operators.get("structured_residual")
    levels = component_levels(config)
    cat = processes.index("cat")
    if sr is not None and sr.mode == "on":
        for f in sr.levels or []:
            tau = abs(rng.normal(0.0, pr.tau_sd))
            eff = np.zeros((len(levels[f]), len(processes)))
            eff[:, cat] = rng.normal(0.0, tau, size=len(levels[f]))
            level_effects[f] = eff
            taus[f] = float(tau)
        for a, b in sr.pairs or []:
            tau = abs(rng.normal(0.0, pr.tau_sd))
            eff = np.zeros((len(levels[a]), len(levels[b]), len(processes)))
            eff[:, :, cat] = rng.normal(0.0, tau, size=(len(levels[a]), len(levels[b])))
            pair_effects[(a, b)] = eff
            taus[f"{a}×{b}"] = float(tau)

    n = pr.noise

    def scale(name: str) -> float:
        if f"{name}_log_mu" in n:
            return float(np.exp(rng.normal(n[f"{name}_log_mu"], n[f"{name}_log_sd"])))
        return float(abs(rng.normal(0.0, n[f"{name}_halfnormal_sd"])))

    from gymlab.calibrate.noise import BOUNDED, form_of

    form = form_of(pr.raw)
    if form == BOUNDED:  # σ_tot log-normal, w beta (D-075)
        first = float(np.exp(rng.normal(n["sigma_tot_log_mu"], n["sigma_tot_log_sd"])))
        second = float(rng.beta(n["noise_w_a"], n["noise_w_b"]))
    else:
        first, second = scale("sigma_abs"), scale("sigma_rel")
    noise = NoiseParams(sigma_abs=first, sigma_rel=second, lod=detection_limit(config, pr.raw),
                        y_max=config.measurement.scale()[1], form=form)  # fmt: skip
    binding = {
        name: float(np.exp(rng.normal(lmu, lsd))) for name, (lmu, lsd) in pr.binding().items()
    }
    num_levels = numeric_levels(config)
    conc_f, temp_f = config.factor_for("concentration"), config.factor_for("temperature")
    conc = num_levels.get(conc_f) if conc_f else None
    a0, b_eq = t2_amounts(config, pr.raw)  # the same source as the model (D-056)
    return WorldParams(
        processes=processes,
        lfer=LFER(
            alpha=jnp.asarray([alpha[p] for p in processes]),
            beta=jnp.asarray(beta),
            gamma=jnp.zeros((len(processes), 0)),
            order=jnp.asarray(order),
            energy=jnp.asarray(energy),
        ),
        pairs=np.zeros((0, 2), dtype=int),
        gate=gate,
        level_effects=level_effects,
        pair_effects=pair_effects,
        noise=noise,
        t_ref_c=float(np.median(num_levels[temp_f])) if temp_f else 25.0,
        c_ref=float(np.median(conc)) if conc else 1.0,
        time_h=reaction_time_h(config, pr.raw)
        if config.factor_for("time") is None
        else float("nan"),
        family="t2_ode" if config.template == "T2" else "t1_reduced",
        binding=binding,
        a0_m=a0,
        b_equiv=b_eq,
        residual_tau=taus,
    )


def make_world(
    config: ChemistryConfig,
    params: WorldParams,
    encoder: DesignEncoder,
    draw_index: int,
    seed: int,
    dials: dict[str, float] | None = None,
    layers: tuple[dict[str, Any], ...] = (),
) -> World:
    """A world; ``dials`` (Section 9.1) transform the parameters and are part of its identity."""
    dials = {k: float(v) for k, v in (dials or {}).items() if float(v) != 0.0}
    if dials:
        from gymlab.worlds.design import candidate_pool
        from gymlab.worlds.dials import apply_dials

        params, extra = apply_dials(params, encoder.encode(candidate_pool(config)), dials,
                                    config.measurement.fraction(0.10), seed=seed,
                                    config=config)  # fmt: skip
        layers = (*layers, *extra)  # a hidden phenomenon joins the world's identity
    return World(config=config, params=params, encoder=encoder, draw_index=draw_index,
                 seed=seed, dials=dials, layers=layers)  # fmt: skip


def prior_world(config: ChemistryConfig, seed: int, encoder: DesignEncoder | None = None,
                dials: dict[str, float] | None = None) -> World:  # fmt: skip
    """A world drawn from the prior (draw index -1 marks "no posterior")."""
    enc = encoder or shields_encoder(config)
    return make_world(config, sample_prior_params(config, enc, seed), enc, draw_index=-1,
                      seed=seed, dials=dials)  # fmt: skip


SYNTHETIC_Z_SEED = 20261125


def default_encoder(config: ChemistryConfig) -> DesignEncoder:
    """Catalogue descriptors when the chemistry has a levels table, else seeded synthetic ones
    (the toy configuration has no catalogue entries; Section 8.5)."""
    from gymlab.descriptors.catalogue import TABLES
    from gymlab.worlds.design import synthetic_z_tables

    if (TABLES / f"{config.chemistry.split('_')[0]}_levels_{config.catalogue}.csv").exists():
        return shields_encoder(config)
    return DesignEncoder(config, synthetic_z_tables(config, SYNTHETIC_Z_SEED))
