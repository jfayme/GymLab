"""The PyMC calibration model: reduced-form catalysis world (Sections 5.4, 6.1–6.4).

    ln k′_j = α_j + β_j · z + n_j ln(c/c_ref) − (E_j/R)(1/T − 1/T_ref) + u_j  (j: cat, side, dec)
    u_cat   = Σ_f τ_f · e_f[level_f] + Σ_pairs τ_pq · e_pq[level_p, level_q]  (non-centred)
    π       = σ(s · (z_g − θ_g) / w_g)                                       (steric gate)
    μ       = 100 · k′_cat π / (k′_cat π + k′_side) · (1 − exp(−(k′_cat π + k′_side) Λ))
    Λ       = (1 − exp(−k′_dec t)) / k′_dec

The likelihood (Section 6.2) has σ = σ_abs + σ_rel · μ. Exact zeros are left-censored at the
detection limit ℓ: log Φ((ℓ − μ)/σ). Yields of 100 are right-censored at 99.5. Every other
point uses a Normal density, or Student-t (ν = 4) in the robust variant.

``world_params`` turns one draw into the WorldParams the worlds evaluate with the same
equations in JAX. A test checks the two implementations agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from gymlab.calibrate.priors import PROCESSES, PriorSpec
from gymlab.config import ChemistryConfig
from gymlab.kinetics.rates import KELVIN, LFER, R_KJ
from gymlab.worlds.design import DesignEncoder, Encoded, component_levels
from gymlab.worlds.params import GateParams, NoiseParams, WorldParams

CENSOR_HIGH = 99.5


@dataclass(frozen=True)
class ModelSpec:
    """Structure of the model: which descriptors, signs, gate, residual terms."""

    descriptor_names: tuple[str, ...]
    signs: dict[tuple[int, int], float]  # (process, descriptor) -> ±1
    gate: tuple[str, float, tuple[str, ...]] | None  # descriptor, sign, targets
    residual_levels: tuple[str, ...]
    residual_pairs: tuple[tuple[str, str], ...]
    n_levels: dict[str, int]
    t_ref_c: float
    c_ref: float
    t_rxn_h: float
    lod: float
    robust: bool = False
    side_delta_sd: float | None = None  # β_side ~ Normal(β_cat, δ) when set
    residual_on_side: bool = False  # random effects shared by turnover and side reaction


def model_spec(config: ChemistryConfig, encoder: DesignEncoder, priors: PriorSpec,
               robust: bool = False) -> ModelSpec:  # fmt: skip
    names = encoder.descriptor_names
    signs = {}
    for key, s in config.signs.items():
        proc, ref = key.split(":")
        signs[(PROCESSES.index(proc), names.index(ref))] = 1.0 if s.sign == "+" else -1.0
    thr = config.operators.get("threshold")
    gate = None
    if thr is not None and thr.mode == "on" and isinstance(thr.on, str):
        gate = (thr.on, -1.0 if thr.sign == "-" else 1.0, (thr.target or "cat",))
    sr = config.operators.get("structured_residual")
    on = sr is not None and sr.mode == "on"
    t_levels = config.factors["temperature"].levels
    c_levels = config.factors["concentration"].levels
    assert isinstance(t_levels, list) and isinstance(c_levels, list)
    return ModelSpec(
        descriptor_names=names,
        signs=signs,
        gate=gate,
        residual_levels=tuple(sr.levels or []) if on and sr else (),
        residual_pairs=tuple(tuple(p) for p in (sr.pairs or [])) if on and sr else (),  # type: ignore[misc]
        n_levels={f: len(v) for f, v in component_levels(config).items()},
        t_ref_c=float(np.median([float(x) for x in t_levels])),
        c_ref=float(np.median([float(x) for x in c_levels])),
        t_rxn_h=priors.t_rxn_h,
        lod=priors.noise["lod"],
        robust=robust,
        side_delta_sd=priors.raw["beta"].get("side_delta_sd"),
        residual_on_side="side" in priors.raw["random_effects"].get("targets", ["cat"]),
    )


def _beta(spec: ModelSpec, sd: float, side_delta_sd: float | None) -> Any:
    """Slopes (P, M): signed entries ±HalfNormal, the rest Normal (Appendix A).

    With ``side_delta_sd`` set, the side process's slopes are the turnover slopes plus a
    small deviation, β_side ~ Normal(β_cat, δ). The side reaction runs through the same
    intermediate (Section 5.1), so descriptors shift selectivity less than activity (D-034).
    """
    p, m = len(PROCESSES), len(spec.descriptor_names)
    free = pm.Normal("beta_free", 0.0, sd, shape=(p, m))
    beta = free
    if spec.signs:
        keys = sorted(spec.signs)
        mag = pm.HalfNormal("beta_signed", sd, shape=len(keys))
        for i, (pi, mi) in enumerate(keys):
            beta = pt.set_subtensor(beta[pi, mi], spec.signs[(pi, mi)] * mag[i])
    if side_delta_sd is not None:
        delta = pm.Normal("beta_side_delta", 0.0, side_delta_sd, shape=m)
        beta = pt.set_subtensor(beta[1], beta[0] + delta)
    return pm.Deterministic("beta", beta)


def mean_yield(spec: ModelSpec, enc: Encoded, v: dict[str, Any]) -> Any:
    """μ (%) from model variables; written with pytensor so it runs inside the PyMC graph."""
    z = pt.as_tensor(enc.z)
    lnc = pt.as_tensor(np.log(enc.concentration / spec.c_ref))
    inv_t = pt.as_tensor(1.0 / (enc.temperature + KELVIN) - 1.0 / (spec.t_ref_c + KELVIN))
    lnk = (v["alpha"][None, :] + pt.dot(z, v["beta"].T) + v["order"][None, :] * lnc[:, None]
           - (v["energy"][None, :] / R_KJ) * inv_t[:, None])  # fmt: skip
    u_cat = pt.zeros(enc.z.shape[0])
    for f in spec.residual_levels:
        idx = enc.level_index[:, enc.component_names.index(f)]
        u_cat = u_cat + v[f"tau_{f}"] * v[f"re_{f}"][idx]
    for a, b in spec.residual_pairs:
        ia = enc.level_index[:, enc.component_names.index(a)]
        ib = enc.level_index[:, enc.component_names.index(b)]
        u_cat = u_cat + v[f"tau_{a}_{b}"] * v[f"re_{a}_{b}"][ia, ib]
    kc = pt.exp(lnk[:, 0] + u_cat)
    ks = pt.exp(lnk[:, 1] + u_cat) if spec.residual_on_side else pt.exp(lnk[:, 1])
    kd = pt.exp(lnk[:, 2])
    if spec.gate is not None:
        col = spec.descriptor_names.index(spec.gate[0])
        pi = pt.sigmoid(spec.gate[1] * (enc.z[:, col] - v["gate_theta"]) / v["gate_width"])
        if "cat" in spec.gate[2]:
            kc = kc * pi
        if "side" in spec.gate[2]:
            ks = ks * pi
    t = spec.t_rxn_h
    lam = -pt.expm1(-kd * t) / kd
    total = kc + ks
    return 100.0 * kc / total * -pt.expm1(-total * lam)


def build_model(
    spec: ModelSpec,
    priors: PriorSpec,
    enc: Encoded,
    y: np.ndarray | None = None,
    pool: Encoded | None = None,
) -> pm.Model:
    """The PyMC model. With ``y`` it holds the likelihood of the calibration rows ``enc``;
    with ``pool`` it also records μ over those designs (prior or posterior predictive)."""
    with pm.Model() as model:
        a_cat = priors.alpha("cat")
        alpha_cat = pm.Normal("alpha_cat", a_cat["mu"], a_cat["sd"])
        a_side = priors.alpha("side")
        alpha_side = pm.Normal("alpha_side", alpha_cat + a_side["offset"], a_side["sd"])
        a_dec = priors.alpha("dec")
        alpha_dec = pm.Normal("alpha_dec", a_dec["mu"], a_dec["sd"])
        alpha = pm.Deterministic("alpha", pt.stack([alpha_cat, alpha_side, alpha_dec]))
        beta = _beta(spec, priors.beta_sd, spec.side_delta_sd)
        order = pm.Normal("order", np.array([priors.order(p)[0] for p in PROCESSES]),
                          np.array([priors.order(p)[1] for p in PROCESSES]))  # fmt: skip
        lo, hi = priors.energy_bounds
        energy = pm.TruncatedNormal("energy", mu=np.array([priors.energy(p)[0] for p in PROCESSES]),
                                    sigma=np.array([priors.energy(p)[1] for p in PROCESSES]),
                                    lower=lo, upper=hi)  # fmt: skip
        v: dict[str, Any] = {"alpha": alpha, "beta": beta, "order": order, "energy": energy}
        if spec.gate is not None:
            v["gate_theta"] = pm.Normal("gate_theta", *priors.gate_theta)
            offset, sd = priors.gate_width
            v["gate_width"] = pm.Deterministic(
                "gate_width", offset + pm.HalfNormal("gate_width_raw", sd)
            )
        for f in spec.residual_levels:
            v[f"tau_{f}"] = pm.HalfNormal(f"tau_{f}", priors.tau_sd)
            v[f"re_{f}"] = pm.Normal(f"re_{f}", 0.0, 1.0, shape=spec.n_levels[f])
        for a, b in spec.residual_pairs:
            v[f"tau_{a}_{b}"] = pm.HalfNormal(f"tau_{a}_{b}", priors.tau_sd)
            v[f"re_{a}_{b}"] = pm.Normal(f"re_{a}_{b}", 0.0, 1.0,
                                         shape=(spec.n_levels[a], spec.n_levels[b]))  # fmt: skip
        n = priors.noise
        sigma_abs = pm.HalfNormal("sigma_abs", n["sigma_abs_halfnormal_sd"])
        sigma_rel = pm.HalfNormal("sigma_rel", n["sigma_rel_halfnormal_sd"])
        if pool is not None:
            pm.Deterministic("mu_pool", mean_yield(spec, pool, v))
        if y is not None:
            mu = mean_yield(spec, enc, v)
            pm.Deterministic("mu", mu)
            ll = log_likelihood(np.asarray(y, float), mu, sigma_abs, sigma_rel, spec.lod,
                                spec.robust)  # fmt: skip
            pm.Potential("likelihood", ll)
    return model


def log_likelihood(y: np.ndarray, mu: Any, sigma_abs: Any, sigma_rel: Any, lod: float,
                   robust: bool = False) -> Any:  # fmt: skip
    """Censored likelihood of Section 6.2, summed over the rows."""
    sigma = sigma_abs + sigma_rel * mu
    zero = y <= 0.0
    top = y >= 100.0
    mid = ~(zero | top)
    out = pt.as_tensor(0.0)
    if zero.any():
        out = out + pt.sum(pm.logcdf(pm.Normal.dist(mu[zero], sigma[zero]), lod))
    if top.any():
        out = out + pt.sum(pm.logccdf(pm.Normal.dist(mu[top], sigma[top]), CENSOR_HIGH))
    if mid.any():
        dist = (pm.StudentT.dist(nu=4, mu=mu[mid], sigma=sigma[mid]) if robust
                else pm.Normal.dist(mu[mid], sigma[mid]))  # fmt: skip
        out = out + pt.sum(pm.logp(dist, y[mid]))
    return out


def world_params(spec: ModelSpec, draw: dict[str, np.ndarray]) -> WorldParams:
    """One draw (variable name -> value) as the parameters a World evaluates."""
    import jax.numpy as jnp

    p = len(PROCESSES)
    level_effects = {}
    targets = [0, 1] if spec.residual_on_side else [0]
    for f in spec.residual_levels:
        eff = np.zeros((spec.n_levels[f], p))
        for j in targets:
            eff[:, j] = float(draw[f"tau_{f}"]) * np.asarray(draw[f"re_{f}"])
        level_effects[f] = eff
    pair_effects = {}
    for a, b in spec.residual_pairs:
        eff = np.zeros((spec.n_levels[a], spec.n_levels[b], p))
        for j in targets:
            eff[:, :, j] = float(draw[f"tau_{a}_{b}"]) * np.asarray(draw[f"re_{a}_{b}"])
        pair_effects[(a, b)] = eff
    gate = None
    if spec.gate is not None:
        gate = GateParams(spec.gate[0], float(draw["gate_theta"]), float(draw["gate_width"]),
                          spec.gate[1], spec.gate[2])  # fmt: skip
    return WorldParams(
        processes=PROCESSES,
        lfer=LFER(
            alpha=jnp.asarray(draw["alpha"]),
            beta=jnp.asarray(draw["beta"]),
            gamma=jnp.zeros((p, 0)),
            order=jnp.asarray(draw["order"]),
            energy=jnp.asarray(draw["energy"]),
        ),
        pairs=np.zeros((0, 2), dtype=int),
        gate=gate,
        level_effects=level_effects,
        pair_effects=pair_effects,
        noise=NoiseParams(float(draw["sigma_abs"]), float(draw["sigma_rel"]), lod=spec.lod),
        t_ref_c=spec.t_ref_c,
        c_ref=spec.c_ref,
        time_h=spec.t_rxn_h,
    )
