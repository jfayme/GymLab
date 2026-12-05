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
        heavy = {
            str(f): float(nu) for f, nu in pr.raw["random_effects"].get("heavy_tail", {}).items()
        }  # change 3 (D-075)
        for f in sr.levels or []:
            tau = abs(rng.normal(0.0, pr.tau_sd))
            eff = np.zeros((len(levels[f]), len(processes)))
            eff[:, cat] = (tau * rng.standard_t(heavy[f], size=len(levels[f])) if f in heavy
                           else rng.normal(0.0, tau, size=len(levels[f])))  # fmt: skip
            level_effects[f] = eff
            taus[f] = float(tau)
        for a, b in sr.pairs or []:
            tau = abs(rng.normal(0.0, pr.tau_sd))
            eff = np.zeros((len(levels[a]), len(levels[b]), len(processes)))
            eff[:, :, cat] = rng.normal(0.0, tau, size=(len(levels[a]), len(levels[b])))
            pair_effects[(a, b)] = eff
            taus[f"{a}×{b}"] = float(tau)

    v3 = _version3_draws(config, encoder, pr, seed, beta, level_effects, processes)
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
            alpha=np.asarray([alpha[p] for p in processes], dtype=np.float64),
            beta=np.asarray(beta, dtype=np.float64),
            gamma=np.zeros((len(processes), 0), dtype=np.float64),
            order=np.asarray(order, dtype=np.float64),
            energy=np.asarray(energy, dtype=np.float64),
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
        **v3,
    )


def _version3_draws(config: ChemistryConfig, encoder: DesignEncoder, pr: PriorSpec, seed: int,
                    beta: np.ndarray, level_effects: dict[str, np.ndarray],
                    processes: tuple[str, ...]) -> dict[str, Any]:  # fmt: skip
    """Version 3's priors (D-075), from their own streams so version 2's draws stay the same:
    the horseshoe overwrites the factor's slopes (change 4); a GP part joins its correction
    (change 6a). ``beta`` and ``level_effects`` are updated in place."""
    raw = pr.raw
    out: dict[str, Any] = {}
    heavy = raw["random_effects"].get("heavy_tail", {})
    if heavy:
        out["residual_nu"] = {str(f): float(nu) for f, nu in heavy.items()}
    hs = raw["beta"].get("horseshoe")
    refs = encoder.descriptor_names
    if hs:
        r = np.random.default_rng(np.random.SeedSequence([seed, 0x45]))
        f = str(hs["factor"])
        cols = [i for i, ref in enumerate(refs) if ref.startswith(f"{f}.")]
        q = len(cols)
        p0, df, s = float(hs["p0"]), float(hs.get("slab_df", 4.0)), float(hs.get("slab_scale", 1.0))
        n_lv = len(component_levels(config)[f])
        tau = abs(r.standard_cauchy()) * p0 / max(q - p0, 1.0) / np.sqrt(n_lv)
        lam = np.abs(r.standard_cauchy(size=q))
        c2 = 1.0 / r.gamma(df / 2.0, 2.0 / (df * s**2))
        lam_t = np.sqrt(c2 * lam**2 / (c2 + tau**2 * lam**2))
        slopes = tau * lam_t[None, :] * r.normal(size=(len(processes), q))
        keep = beta[:, cols] != 0.0  # slopes the configuration fixes at zero stay zero
        # a slope the configuration signs keeps its signed draw, as in the model, where the
        # sign's HalfNormal replaces the horseshoe on that entry (calibrate/model.py, _beta)
        signed = np.array([[_sign_of(config, p, refs[c]) is not None for c in cols]
                           for p in processes], dtype=bool).reshape(len(processes), q)  # fmt: skip
        beta[:, cols] = np.where(keep, np.where(signed, beta[:, cols], slopes), 0.0)
        side_sd = raw["beta"].get("side_delta_sd")
        if side_sd is not None and "side" in processes and "cat" in processes:
            si, ci = processes.index("side"), processes.index("cat")
            side = beta[ci, cols] + r.normal(0.0, float(side_sd), size=q)
            beta[si, cols] = np.where(keep[si], side, 0.0)  # the mask applies last, as in the model
    gp = raw["random_effects"].get("gp")
    if gp and str(gp["factor"]) in level_effects:
        r = np.random.default_rng(np.random.SeedSequence([seed, 0x47]))
        f = str(gp["factor"])
        x = encoder.z_tables[f].to_numpy(dtype=float)
        eta = abs(r.normal(0.0, pr.tau_sd))
        ell = float(np.exp(r.normal(np.log(np.sqrt(x.shape[1])), 0.5)))
        k = gp_kernel(x, x, eta, ell) + 1e-6 * np.eye(len(x))
        values = np.linalg.cholesky(k) @ r.normal(size=len(x))
        level_effects[f][:, processes.index("cat")] += values
        out["residual_gp"] = {f: (float(eta), ell)}
        out["residual_gp_f"] = {f: values}
    return out


def gp_kernel(a: np.ndarray, b: np.ndarray, eta: float, ell: float) -> np.ndarray:
    """The squared-exponential kernel of the GP correction (change 6a)."""
    d2 = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    out: np.ndarray = eta**2 * np.exp(-d2 / (2.0 * ell**2))
    return out


# The plan's mechanistic-share floor (Section 9.1), for calibrated worlds (D-075). A dial means
# the same in every world, so a calibrated world it pushes below the floor is rejected, never
# capped (PI, D-090). Prior worlds (draw index -1) are not checked.
MECHANISTIC_FLOOR = 0.5


class WorldRejected(ValueError):
    """A calibrated world whose dials push its mechanistic share below the floor (D-090)."""


def make_world(
    config: ChemistryConfig,
    params: WorldParams,
    encoder: DesignEncoder,
    draw_index: int,
    seed: int,
    dials: dict[str, float] | None = None,
    layers: tuple[dict[str, Any], ...] = (),
) -> World:
    """A world; ``dials`` (Section 9.1) transform the parameters and are part of its identity.

    A calibrated world (a posterior draw, ``draw_index`` >= 0) that meets MECHANISTIC_FLOOR and
    whose dials push its mechanistic share (``dials.descriptor_share``) below it raises
    WorldRejected (D-090). A world already below the floor at dial 0 is the core floor's matter
    (D-075; plan task P3.4), not this check's."""
    dials = {k: float(v) for k, v in (dials or {}).items() if float(v) != 0.0}
    if dials:
        from gymlab.worlds.design import candidate_pool
        from gymlab.worlds.dials import apply_dials, descriptor_share

        pool = encoder.encode(candidate_pool(config))
        before = descriptor_share(params, pool) if draw_index >= 0 else 0.0
        params, extra = apply_dials(params, pool, dials, config.measurement.fraction(0.10),
                                    seed=seed, config=config)  # fmt: skip
        layers = (*layers, *extra)  # a hidden phenomenon joins the world's identity
        after = descriptor_share(params, pool) if draw_index >= 0 else 0.0
        if before >= MECHANISTIC_FLOOR > after:
            raise WorldRejected(
                f"draw {draw_index}, seed {seed}, dials {dials}: mechanistic share {before:.3f} "
                f"pushed to {after:.3f}, below the floor {MECHANISTIC_FLOOR}"
            )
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
