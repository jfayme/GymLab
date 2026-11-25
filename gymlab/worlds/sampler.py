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

from gymlab.calibrate.priors import PROCESSES, PriorSpec, load_priors, truncated_normal
from gymlab.config import ChemistryConfig
from gymlab.descriptors.lookup import level_descriptors
from gymlab.kinetics.rates import LFER
from gymlab.worlds.design import DesignEncoder, component_levels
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
    alpha: dict[str, float] = {}
    for p in PROCESSES:
        spec = pr.alpha(p)
        base = alpha[spec["relative_to"]] + spec["offset"] if "relative_to" in spec else spec["mu"]
        alpha[p] = float(rng.normal(base, spec["sd"]))
    beta = np.zeros((len(PROCESSES), len(refs)))
    for i, p in enumerate(PROCESSES):
        for j, ref in enumerate(refs):
            sign = _sign_of(config, p, ref)
            draw = rng.normal(0.0, pr.beta_sd)
            beta[i, j] = abs(draw) * sign if sign is not None else draw
    side_delta = pr.raw["beta"].get("side_delta_sd")
    if side_delta is not None:  # β_side ~ Normal(β_cat, δ), as the PyMC model (D-034)
        beta[1] = beta[0] + rng.normal(0.0, float(side_delta), size=len(refs))
    order = np.array([rng.normal(*pr.order(p)) for p in PROCESSES])
    lo, hi = pr.energy_bounds
    energy = np.array([truncated_normal(rng, *pr.energy(p), lo, hi) for p in PROCESSES])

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
    sr = config.operators.get("structured_residual")
    levels = component_levels(config)
    cat = PROCESSES.index("cat")
    if sr is not None and sr.mode == "on":
        for f in sr.levels or []:
            tau = abs(rng.normal(0.0, pr.tau_sd))
            eff = np.zeros((len(levels[f]), len(PROCESSES)))
            eff[:, cat] = rng.normal(0.0, tau, size=len(levels[f]))
            level_effects[f] = eff
        for a, b in sr.pairs or []:
            tau = abs(rng.normal(0.0, pr.tau_sd))
            eff = np.zeros((len(levels[a]), len(levels[b]), len(PROCESSES)))
            eff[:, :, cat] = rng.normal(0.0, tau, size=(len(levels[a]), len(levels[b])))
            pair_effects[(a, b)] = eff

    n = pr.noise
    noise = NoiseParams(
        sigma_abs=float(abs(rng.normal(0.0, n["sigma_abs_halfnormal_sd"]))),
        sigma_rel=float(abs(rng.normal(0.0, n["sigma_rel_halfnormal_sd"]))),
        lod=n["lod"],
    )
    centre = config.factors["temperature"].levels
    c_levels = config.factors["concentration"].levels
    assert isinstance(centre, list) and isinstance(c_levels, list)
    return WorldParams(
        processes=PROCESSES,
        lfer=LFER(
            alpha=jnp.asarray([alpha[p] for p in PROCESSES]),
            beta=jnp.asarray(beta),
            gamma=jnp.zeros((len(PROCESSES), 0)),
            order=jnp.asarray(order),
            energy=jnp.asarray(energy),
        ),
        pairs=np.zeros((0, 2), dtype=int),
        gate=gate,
        level_effects=level_effects,
        pair_effects=pair_effects,
        noise=noise,
        t_ref_c=float(np.median([float(x) for x in centre])),
        c_ref=float(np.median([float(x) for x in c_levels])),
        time_h=pr.t_rxn_h,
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
    return World(config=config, params=params, encoder=encoder, draw_index=draw_index,
                 seed=seed, dials=dict(dials or {}), layers=layers)  # fmt: skip


def prior_world(config: ChemistryConfig, seed: int, encoder: DesignEncoder | None = None) -> World:
    """A world drawn from the prior (draw index -1 marks "no posterior")."""
    enc = encoder or shields_encoder(config)
    return make_world(config, sample_prior_params(config, enc, seed), enc, draw_index=-1, seed=seed)
