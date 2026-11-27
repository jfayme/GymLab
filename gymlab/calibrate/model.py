"""The PyMC calibration model (Sections 5.2–5.4, 6.1–6.4).

    ln k_j = α_j + β_j · z + n_j ln(c/c_ref) − (E_j/R)(1/T − 1/T_ref) + u_j
    u_cat  = Σ_f τ_f · e_f[level_f] + Σ_pairs τ_pq · e_pq[level_p, level_q]  (non-centred)
    π      = σ(s · (z_g − θ_g) / w_g)                                       (steric gate)

Two model families:

- ``t1_reduced`` (Shields): processes cat, side, dec as pseudo-first-order k′ (h⁻¹), with
  the closed form μ = 100 · k′_cat π / (k′_cat π + k′_side) · (1 − exp(−(k′_cat π + k′_side) Λ)),
  Λ = (1 − exp(−k′_dec t)) / k′_dec;
- ``t2_ode`` (toy): the T2 cycle with activation and first- and second-order deactivation,
  solved as an ODE by ``kinetics.modules.t2_yield``, the same JAX function the worlds use,
  wrapped for PyMC with ``pytensor.wrap_jax``.

The likelihood (Section 6.2) has σ = σ_abs + σ_rel · μ. Exact zeros are left-censored at the
detection limit ℓ: log Φ((ℓ − μ)/σ). Saturated values are right-censored at the
configuration's limit (Shields: 100 reported, censored at 99.5; D-056). Every other
point uses a Normal density, or Student-t (ν = 4) in the robust variant.

Structural options compared by ``calibrate.select`` (P1.6; D-038), all in closed form for the
``t1_reduced`` family (``kinetics.reduced.structured_yield``, shared with the worlds):

- ``matching``: γ terms z_m z_n on ln k_cat for every descriptor pair across two components,
  under a regularised horseshoe (Appendix A);
- ``product_inhibition``: κ0 = S0/K_P at c_ref, scaling with c;
- ``off_cycle``: a component traps the catalyst, Φ = 1 + exp(α_off + β_off · z_comp) · c/c_ref;
- ``template = "T2"``: second order in the reactant pair, the partner in excess.

``world_params`` turns one draw into the WorldParams a World evaluates with the same
equations in JAX. Tests check the two agree.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pymc as pm
import pytensor.tensor as pt
from pytensor.gradient import disconnected_grad
from pytensor.link.jax.ops import wrap_jax

from gymlab.calibrate.noise import AFFINE, BOUNDED, form_of
from gymlab.calibrate.noise import pair as noise_pair
from gymlab.calibrate.noise import sd as noise_sd
from gymlab.calibrate.priors import (
    PriorSpec,
    detection_limit,
    process_descriptors,
    reaction_time_h,
    t2_amounts,
)
from gymlab.config import ChemistryConfig
from gymlab.kinetics.rates import KELVIN, LFER, R_KJ
from gymlab.kinetics.reduced import (
    exposure_first_order,
    exposure_second_order,
    exposure_with_activation,
    structured_yield,
)
from gymlab.worlds.design import DesignEncoder, Encoded, component_levels, numeric_levels
from gymlab.worlds.params import GateParams, NoiseParams, WorldParams

BINDING = ("K_iA", "K_A", "K_B")


@dataclass(frozen=True)
class ModelSpec:
    """Structure of the model: processes, descriptors, signs, gate, residual terms."""

    processes: tuple[str, ...]
    family: str  # "t1_reduced" or "t2_ode"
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
    has_order: bool = True
    has_temperature: bool = True  # False: no Arrhenius terms and no activation energies
    robust: bool = False
    side_delta_sd: float | None = None  # β_side ~ Normal(β_cat, δ) when set
    beta_mask: tuple[tuple[int, int], ...] = ()  # (process, descriptor) slopes fixed at 0
    residual_on_side: bool = False  # random effects shared by turnover and side reaction
    a0_m: float | None = None  # T2 ODE only; from the fixed conditions (D-056)
    b_equiv: float | None = None  # T2 (ODE family, or the closed-form T2 template) only
    y_low: float = 0.0  # reported range: at or below y_low = below the detection limit
    y_high: float = 100.0  # at or above y_high = saturated
    censor_high: float | None = None  # right-censoring limit for saturated rows
    noise_form: str = "affine"  # "bounded" from version 3 (calibrate/noise.py; D-075)
    # version 3 (D-075): Student-t corrections (factor, ν); the horseshoe on a component's
    # slopes (factor, p0, slab df, slab scale); a GP correction (factor, level descriptor rows)
    heavy_tail: tuple[tuple[str, float], ...] = ()
    protocol_version: int = 2  # the configuration's version: version 3's rules apply from 3
    horseshoe: tuple[str, float, float, float] | None = None
    gp_residual: tuple[str, tuple[tuple[float, ...], ...]] | None = None
    # structural options (P1.6)
    matching: tuple[tuple[str, str], ...] = ()  # component pairs with γ terms on ln k_cat
    product_inhibition: bool = False
    off_cycle: str | None = None  # component that traps the catalyst
    template: str = "T1"  # "T1" or "T2" (closed form; t1_reduced family only)
    activation: bool = False  # precatalyst activation (closed form, P1.12)
    deactivation_2nd: bool = False  # second-order deactivation (closed form, P1.12)
    loading_ref: float = 1.0  # mol%: k' scales with loading / loading_ref when loading varies
    # Gates proposed by the activity-cliff screen (D-047): (descriptor, sign, targets, θ prior
    # mean, θ prior sd). They multiply with the configuration's gate (AND logic).
    extra_gates: tuple[tuple[str, float, tuple[str, ...], float, float], ...] = ()

    def pidx(self, name: str) -> int:
        return self.processes.index(name)

    def descriptors_of(self, component: str) -> list[int]:
        return [m for m, ref in enumerate(self.descriptor_names) if ref.split(".")[0] == component]

    def matching_pairs(self) -> np.ndarray:
        """(Q, 2) descriptor-index pairs of the γ terms, in a fixed order."""
        out = [(m, n) for a, b in self.matching
               for m in self.descriptors_of(a) for n in self.descriptors_of(b)]  # fmt: skip
        return np.asarray(out, dtype=int).reshape(-1, 2)

    def with_structure(self, **changes: Any) -> ModelSpec:
        if self.family != "t1_reduced" and set(changes) - {"matching", "extra_gates"}:
            raise ValueError("only matching and gates are available for the T2 ODE family")
        return replace(self, **changes)

    @property
    def structure_label(self) -> str:
        parts = [f"matching:{a}-{b}" for a, b in self.matching]
        parts += ["product_inhibition"] if self.product_inhibition else []
        parts += [f"off_cycle:{self.off_cycle}"] if self.off_cycle else []
        parts += ["template:T2"] if self.template == "T2" else []
        parts += ["activation"] if self.activation else []
        parts += ["deactivation_2nd"] if self.deactivation_2nd else []
        parts += [f"gate:{g[0]}{'+' if g[1] > 0 else '-'}" for g in self.extra_gates]
        return " + ".join(parts) or "base"


def model_spec(config: ChemistryConfig, encoder: DesignEncoder, priors: PriorSpec,
               robust: bool = False) -> ModelSpec:  # fmt: skip
    processes = tuple(config.processes)
    names = encoder.descriptor_names
    signs = {}
    for key, s in config.signs.items():
        proc, ref = key.split(":")
        signs[(processes.index(proc), names.index(ref))] = 1.0 if s.sign == "+" else -1.0
    thr = config.operators.get("threshold")
    gate = None
    if thr is not None and thr.mode == "on" and isinstance(thr.on, str):
        gate = (thr.on, -1.0 if thr.sign == "-" else 1.0, (thr.target or "cat",))
    sr = config.operators.get("structured_residual")
    on = sr is not None and sr.mode == "on"
    levels = numeric_levels(config)
    conc_f, temp_f, load_f = (config.factor_for(q) for q in ("concentration", "temperature",
                                                             "loading"))  # fmt: skip
    conc = levels.get(conc_f) if conc_f else None
    if bool(conc_f) != priors.has_order:  # the order term exists exactly when c varies (D-056)
        raise ValueError(
            f"{config.chemistry}: concentration factor {conc_f!r} but priors order "
            f"{'given' if priors.has_order else 'none'}; they must agree"
        )
    lo, hi = config.measurement.scale()
    a0, b_eq = t2_amounts(config, priors.raw)
    return ModelSpec(
        processes=processes,
        family="t2_ode" if config.template == "T2" else "t1_reduced",
        descriptor_names=names,
        signs=signs,
        gate=gate,
        residual_levels=tuple(sr.levels or []) if on and sr else (),
        residual_pairs=tuple((a, b) for a, b in (sr.pairs or [])) if on and sr else (),
        n_levels={f: len(v) for f, v in component_levels(config).items()},
        t_ref_c=float(np.median(levels[temp_f])) if temp_f else 25.0,
        has_temperature=temp_f is not None,
        loading_ref=float(np.median(levels[load_f])) if load_f else 1.0,
        c_ref=float(np.median(conc)) if conc else 1.0,
        t_rxn_h=reaction_time_h(config, priors.raw)
        if config.factor_for("time") is None
        else float("nan"),
        lod=detection_limit(config, priors.raw),
        y_low=lo,
        y_high=hi,
        censor_high=config.measurement.censor_high,
        has_order=priors.has_order,
        robust=robust,
        side_delta_sd=priors.raw["beta"].get("side_delta_sd"),
        beta_mask=_beta_mask(
            processes, names, process_descriptors(config, priors.raw["beta"], names)
        ),
        residual_on_side="side" in priors.raw["random_effects"].get("targets", ["cat"]),
        noise_form=form_of(priors.raw),
        protocol_version=int(config.version),
        **_version3(priors.raw, encoder),
        a0_m=a0,
        b_equiv=b_eq,
    )


def _version3(raw: dict[str, Any], encoder: DesignEncoder) -> dict[str, Any]:
    """The version 3 options the priors file switches on (D-075); none for version 2."""
    re_ = raw.get("random_effects", {})
    out: dict[str, Any] = {}
    if re_.get("heavy_tail"):
        out["heavy_tail"] = tuple((str(f), float(nu)) for f, nu in re_["heavy_tail"].items())
    hs = raw.get("beta", {}).get("horseshoe")
    if hs:
        out["horseshoe"] = (str(hs["factor"]), float(hs["p0"]), float(hs.get("slab_df", 4.0)),
                            float(hs.get("slab_scale", 1.0)))  # fmt: skip
    gp = re_.get("gp")
    if gp:
        table = encoder.z_tables[str(gp["factor"])]
        out["gp_residual"] = (
            str(gp["factor"]),
            tuple(tuple(float(x) for x in row) for row in table.to_numpy()),
        )
    return out


def _beta_mask(processes: tuple[str, ...], names: tuple[str, ...],
               allowed: dict[str, list[str]]) -> tuple[tuple[int, int], ...]:  # fmt: skip
    """Slopes fixed at zero: for a process listed in ``process_descriptors``, every descriptor
    not in its list."""
    out = []
    for proc, keep in allowed.items():
        unknown = set(keep) - set(names)
        if unknown:
            raise ValueError(f"process_descriptors[{proc}]: unknown descriptors {sorted(unknown)}")
        out += [(processes.index(proc), m) for m, ref in enumerate(names) if ref not in keep]
    return tuple(out)


def _beta(spec: ModelSpec, sd: float) -> Any:
    """Slopes (P, M): signed entries ±HalfNormal, the rest Normal (Appendix A).

    With ``side_delta_sd`` set, the side process's slopes are the turnover slopes plus a
    small deviation, β_side ~ Normal(β_cat, δ). The side reaction runs through the same
    intermediate (Section 5.1), so descriptors shift selectivity less than activity (D-034).
    """
    p, m = len(spec.processes), len(spec.descriptor_names)
    free = pm.Normal("beta_free", 0.0, sd, shape=(p, m))
    beta = free
    if spec.horseshoe is not None:  # change 4 (D-075): regularised horseshoe, non-centred
        factor, p0, slab_df, slab_scale = spec.horseshoe
        cols = [i for i, r in enumerate(spec.descriptor_names) if r.startswith(f"{factor}.")]
        q = len(cols)
        # the information on these slopes comes from the factor's distinct levels (D-075)
        tau0 = p0 / max(q - p0, 1.0) / np.sqrt(spec.n_levels[factor])
        tau = pm.HalfCauchy(f"hs_tau_{factor}", tau0)
        lam = pm.HalfCauchy(f"hs_lambda_{factor}", 1.0, shape=q)  # one per descriptor
        c2 = pm.InverseGamma(f"hs_c2_{factor}", slab_df / 2.0, slab_df * slab_scale**2 / 2.0)
        lam_t = pt.sqrt(c2 * lam**2 / (c2 + tau**2 * lam**2))
        raw = pm.Normal(f"hs_raw_{factor}", 0.0, 1.0, shape=(p, q))
        beta = pt.set_subtensor(beta[:, cols], tau * lam_t[None, :] * raw)
    if spec.signs:
        keys = sorted(spec.signs)
        mag = pm.HalfNormal("beta_signed", sd, shape=len(keys))
        for i, (pi, mi) in enumerate(keys):
            beta = pt.set_subtensor(beta[pi, mi], spec.signs[(pi, mi)] * mag[i])
    if spec.side_delta_sd is not None:
        delta = pm.Normal("beta_side_delta", 0.0, spec.side_delta_sd, shape=m)
        beta = pt.set_subtensor(beta[spec.pidx("side")], beta[spec.pidx("cat")] + delta)
    for pi, mi in spec.beta_mask:
        beta = pt.set_subtensor(beta[pi, mi], 0.0)
    return pm.Deterministic("beta", beta)


def _log_rates(spec: ModelSpec, enc: Encoded, v: dict[str, Any]) -> tuple[Any, Any]:
    """ln k (D, P) without the residual, and the residual u_cat (D,)."""
    z = pt.as_tensor(enc.z)
    inv_t = pt.as_tensor(1.0 / (enc.temperature + KELVIN) - 1.0 / (spec.t_ref_c + KELVIN))
    lnk = v["alpha"][None, :] + pt.dot(z, v["beta"].T)
    if spec.has_temperature:
        lnk = lnk - (v["energy"][None, :] / R_KJ) * inv_t[:, None]
    if spec.has_order:
        lnc = pt.as_tensor(np.log(enc.concentration / spec.c_ref))
        lnk = lnk + v["order"][None, :] * lnc[:, None]
    if spec.matching:
        q = spec.matching_pairs()
        prod = pt.as_tensor(enc.z[:, q[:, 0]] * enc.z[:, q[:, 1]])  # (D, Q)
        cat = spec.pidx("cat")
        lnk = pt.set_subtensor(lnk[:, cat], lnk[:, cat] + pt.dot(prod, v["gamma"]))
    u_cat = pt.zeros(enc.z.shape[0])
    for f in spec.residual_levels:
        idx = enc.level_index[:, enc.component_names.index(f)]
        u_cat = u_cat + v[f"tau_{f}"] * v[f"re_{f}"][idx]
        if f"gp_{f}" in v:  # change 6a
            u_cat = u_cat + v[f"gp_{f}"][idx]
    for a, b in spec.residual_pairs:
        ia = enc.level_index[:, enc.component_names.index(a)]
        ib = enc.level_index[:, enc.component_names.index(b)]
        u_cat = u_cat + v[f"tau_{a}_{b}"] * v[f"re_{a}_{b}"][ia, ib]
    return lnk, u_cat


def gate_list(spec: ModelSpec) -> list[tuple[str, float, tuple[str, ...], str]]:
    """Every gate: (descriptor, sign, targets, parameter suffix). The configuration's gate keeps
    the names gate_theta and gate_width; screened gates add gate_theta_1, gate_width_1, ..."""
    out = [(spec.gate[0], spec.gate[1], spec.gate[2], "")] if spec.gate is not None else []
    out += [(g[0], g[1], g[2], f"_{i}") for i, g in enumerate(spec.extra_gates, start=1)]
    return out


def _gate_factors(spec: ModelSpec, enc: Encoded, v: dict[str, Any]) -> dict[str, Any]:
    """Product of the gate activities acting on each process (AND logic)."""
    out: dict[str, Any] = {}
    for desc, sign, targets, sfx in gate_list(spec):
        col = spec.descriptor_names.index(desc)
        pi = pt.sigmoid(sign * (enc.z[:, col] - v[f"gate_theta{sfx}"]) / v[f"gate_width{sfx}"])
        for t in targets:
            out[t] = pi if t not in out else out[t] * pi
    return out


def mean_yield(spec: ModelSpec, enc: Encoded, v: dict[str, Any],
               parts: dict[str, Any] | None = None) -> Any:  # fmt: skip
    """μ (%) from model variables, inside the PyMC graph. ``parts``, if given, receives the
    closed form's inputs per row (k′_cat, k′_side with gate and residual, Λ, κ0, Φ), which
    integrated LOO needs (calibrate.select)."""
    lnk, u_cat = _log_rates(spec, enc, v)
    kc = pt.exp(lnk[:, spec.pidx("cat")] + u_cat)
    side = lnk[:, spec.pidx("side")]
    ks = pt.exp(side + u_cat) if spec.residual_on_side else pt.exp(side)
    factors = _gate_factors(spec, enc, v)
    if "cat" in factors:
        kc = kc * factors["cat"]
    if "side" in factors:
        ks = ks * factors["side"]
    if spec.family == "t2_ode":
        return _t2_mean(spec, enc, v, lnk, kc, ks)
    t = pt.as_tensor(enc.time_h) if enc.time_h is not None else spec.t_rxn_h
    load: Any = 1.0
    if enc.loading_pct is not None:  # k' carries C(0): it scales with the loading
        load = pt.as_tensor(enc.loading_pct / spec.loading_ref)
        kc, ks = kc * load, ks * load
    kd = pt.exp(lnk[:, spec.pidx("dec")])
    if spec.activation:
        lam = exposure_with_activation(pt.exp(v["alpha_act"]), kd, t, pt)
    elif spec.deactivation_2nd:
        lam = exposure_second_order(kd, pt.exp(v["alpha_dec2"]) * load, t, pt)
    else:
        lam = exposure_first_order(kd, t, pt)
    c_rel = pt.as_tensor(enc.concentration / spec.c_ref)
    kappa0 = pt.exp(v["ln_kappa"]) * c_rel if spec.product_inhibition else None
    phi = None
    if spec.off_cycle is not None:
        zc = pt.as_tensor(enc.z[:, spec.descriptors_of(spec.off_cycle)])
        phi = 1.0 + pt.exp(v["alpha_off"] + pt.dot(zc, v["beta_off"])) * c_rel
    if parts is not None:
        parts.update({"kc": kc, "ks": ks, "lam": lam, "kappa0": kappa0, "phi": phi})
    frac = structured_yield(kc, ks, lam, pt, disconnected_grad, kappa0=kappa0, phi=phi,
                            template=spec.template, b_equiv=spec.b_equiv)  # fmt: skip
    return 100.0 * frac


def _t2_mean(spec: ModelSpec, enc: Encoded, v: dict[str, Any], lnk: Any, kc: Any, ks: Any) -> Any:
    """T2 cycle: the jitted JAX ODE solve (kinetics.modules.t2_yield), wrapped for PyTensor."""
    from gymlab.kinetics.modules import t2_yield

    if enc.time_h is None or enc.loading_pct is None:
        raise ValueError("the T2 model needs time and catalyst loading as factors")
    if spec.a0_m is None or spec.b_equiv is None:
        raise ValueError("the T2 ODE needs substrate_a_M and the B equivalents as fixed conditions")
    a0, b0 = spec.a0_m, spec.a0_m * spec.b_equiv
    d = enc.z.shape[0]
    ones = pt.ones(d)
    params = pt.stack([kc, ks, v["K_iA"] * ones, v["K_A"] * ones, v["K_B"] * ones,
                       pt.exp(lnk[:, spec.pidx("dec")]), pt.exp(lnk[:, spec.pidx("dec2")]),
                       pt.exp(lnk[:, spec.pidx("act")])], axis=1)  # fmt: skip
    solve = wrap_jax(lambda p, c0, t: t2_yield(p, a0, b0, c0, t))
    c0 = pt.as_tensor(a0 * enc.loading_pct / 100.0)
    return 100.0 * solve(params, c0, pt.as_tensor(enc.time_h))


def build_model(
    spec: ModelSpec,
    priors: PriorSpec,
    enc: Encoded,
    y: np.ndarray | None = None,
    pool: Encoded | None = None,
    pointwise: bool = False,
    train: np.ndarray | None = None,
) -> pm.Model:
    """The PyMC model. With ``y`` it holds the likelihood of the calibration rows ``enc``;
    with ``pool`` it also records μ over those designs (prior or posterior predictive).

    ``pointwise`` records each row's log-likelihood (``loglik``) for PSIS-LOO. With ``train``
    (a boolean mask) only those rows enter the likelihood, and ``loglik`` still covers every
    row, so held-out rows are scored by the posterior predictive (k-fold cross-validation)."""
    with pm.Model() as model:
        alphas: dict[str, Any] = {}
        for proc in spec.processes:
            ap = priors.alpha(proc)
            mu = alphas[ap["relative_to"]] + ap["offset"] if "relative_to" in ap else ap["mu"]
            alphas[proc] = pm.Normal(f"alpha_{proc}", mu, ap["sd"])
        alpha = pm.Deterministic("alpha", pt.stack([alphas[p] for p in spec.processes]))
        beta = _beta(spec, priors.beta_sd)
        v: dict[str, Any] = {"alpha": alpha, "beta": beta}
        if spec.has_order:
            orders = np.array([priors.order(p) for p in spec.processes])
            if spec.template == "T2":  # k' carries B0, which scales with c: one more order
                shift = float(priors.structure("template_T2").get("order_shift", 1.0))
                for proc in ("cat", "side"):
                    orders[spec.pidx(proc), 0] += shift
            v["order"] = pm.Normal("order", orders[:, 0], orders[:, 1])
        _structure_priors(spec, priors, v, n_obs=len(y) if y is not None else 50)
        lo, hi = priors.energy_bounds
        v["energy"] = pt.zeros(len(spec.processes))
        if spec.has_temperature:
            v["energy"] = pm.TruncatedNormal(
                "energy", mu=np.array([priors.energy(p)[0] for p in spec.processes]),
                sigma=np.array([priors.energy(p)[1] for p in spec.processes]), lower=lo, upper=hi,
            )  # fmt: skip
        if spec.family == "t2_ode":
            for name, (lmu, lsd) in priors.binding().items():
                v[name] = pm.Deterministic(name, pt.exp(pm.Normal(f"ln_{name}", lmu, lsd)))
        if spec.gate is not None:
            v["gate_theta"] = pm.Normal("gate_theta", *priors.gate_theta)
            offset, sd = priors.gate_width
            v["gate_width"] = pm.Deterministic(
                "gate_width", offset + pm.HalfNormal("gate_width_raw", sd)
            )
        for i, g in enumerate(spec.extra_gates, start=1):  # θ centred on the screen's cut
            v[f"gate_theta_{i}"] = pm.Normal(f"gate_theta_{i}", g[3], g[4])
            offset, sd = priors.gate_width
            v[f"gate_width_{i}"] = pm.Deterministic(
                f"gate_width_{i}", offset + pm.HalfNormal(f"gate_width_raw_{i}", sd)
            )
        heavy = dict(spec.heavy_tail)
        for f in spec.residual_levels:
            v[f"tau_{f}"] = pm.HalfNormal(f"tau_{f}", priors.tau_sd)
            shape = spec.n_levels[f]
            if f in heavy:  # change 3: Student-t corrections
                v[f"re_{f}"] = pm.StudentT(f"re_{f}", nu=heavy[f], mu=0.0, sigma=1.0, shape=shape)
            else:
                v[f"re_{f}"] = pm.Normal(f"re_{f}", 0.0, 1.0, shape=shape)
        if spec.gp_residual is not None:  # change 6a: a correction shared by similar levels
            f, rows = spec.gp_residual
            x = np.asarray(rows, dtype=float)
            d2 = pt.as_tensor(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1))
            eta = pm.HalfNormal(f"gp_eta_{f}", priors.tau_sd)
            ell = pm.LogNormal(f"gp_ell_{f}", float(np.log(np.sqrt(x.shape[1]))), 0.5)
            k = eta**2 * pt.exp(-d2 / (2.0 * ell**2)) + 1e-6 * pt.eye(x.shape[0])
            raw = pm.Normal(f"gp_raw_{f}", 0.0, 1.0, shape=x.shape[0])
            v[f"gp_{f}"] = pm.Deterministic(f"gp_{f}", pt.dot(pt.linalg.cholesky(k), raw))
        for a, b in spec.residual_pairs:
            v[f"tau_{a}_{b}"] = pm.HalfNormal(f"tau_{a}_{b}", priors.tau_sd)
            v[f"re_{a}_{b}"] = pm.Normal(f"re_{a}_{b}", 0.0, 1.0,
                                         shape=(spec.n_levels[a], spec.n_levels[b]))  # fmt: skip
        n = priors.noise
        if spec.noise_form == BOUNDED:  # one total scale and the share at the ends (D-075)
            sigma_abs = pm.LogNormal("sigma_tot", n["sigma_tot_log_mu"], n["sigma_tot_log_sd"])
            sigma_rel = pm.Beta("noise_w", n["noise_w_a"], n["noise_w_b"])
        else:
            sigma_abs, sigma_rel = (
                pm.LogNormal(name, n[f"{name}_log_mu"], n[f"{name}_log_sd"])
                if f"{name}_log_mu" in n else pm.HalfNormal(name, n[f"{name}_halfnormal_sd"])
                for name in ("sigma_abs", "sigma_rel")
            )  # fmt: skip
        if pool is not None:
            pm.Deterministic("mu_pool", mean_yield(spec, pool, v))
        if y is not None:
            parts: dict[str, Any] = {}
            mu = mean_yield(spec, enc, v, parts if pointwise else None)
            pm.Deterministic("mu", mu)
            for name, value in parts.items():
                if value is not None:
                    pm.Deterministic(f"part_{name}", value)
            ll = pointwise_log_likelihood(np.asarray(y, float), mu, sigma_abs, sigma_rel,
                                          spec.lod, spec.robust, y_low=spec.y_low,
                                          y_high=spec.y_high, censor_high=spec.censor_high,
                                          form=spec.noise_form)  # fmt: skip
            if pointwise or train is not None:
                pm.Deterministic("loglik", ll)
            kept = ll if train is None else ll[np.flatnonzero(train)]
            pm.Potential("likelihood", pt.sum(kept))
    return model


def _structure_priors(spec: ModelSpec, priors: PriorSpec, v: dict[str, Any], n_obs: int) -> None:
    """Priors of the structural options that ``spec`` switches on (inside a model context)."""
    if spec.matching:
        hs = priors.structure("matching")
        q = len(spec.matching_pairs())
        p0 = float(hs.get("p0", 1))
        # regularised horseshoe (Piironen and Vehtari 2017), non-centred; pseudo-σ = 1 on ln k
        tau0 = p0 / max(q - p0, 1.0) / np.sqrt(n_obs)
        tau = pm.HalfCauchy("gamma_tau", tau0)
        lam = pm.HalfCauchy("gamma_lambda", 1.0, shape=q)
        df, scale = float(hs.get("slab_df", 4)), float(hs.get("slab_scale", 1.0))
        c2 = pm.InverseGamma("gamma_c2", df / 2.0, df * scale**2 / 2.0)
        lam_t = pt.sqrt(c2 * lam**2 / (c2 + tau**2 * lam**2))
        raw = pm.Normal("gamma_raw", 0.0, 1.0, shape=q)
        v["gamma"] = pm.Deterministic("gamma", tau * lam_t * raw)
    if spec.activation:
        a = priors.structure("activation")["alpha"]
        v["alpha_act"] = pm.Normal("alpha_act", float(a["mu"]), float(a["sd"]))
    if spec.deactivation_2nd:
        a = priors.structure("deactivation_2nd")["alpha"]
        v["alpha_dec2"] = pm.Normal("alpha_dec2", float(a["mu"]), float(a["sd"]))
    if spec.product_inhibition:
        pi = priors.structure("product_inhibition")["ln_kappa"]
        v["ln_kappa"] = pm.Normal("ln_kappa", float(pi["mu"]), float(pi["sd"]))
    if spec.off_cycle is not None:
        oc = priors.structure("off_cycle")
        v["alpha_off"] = pm.Normal("alpha_off", float(oc["alpha"]["mu"]), float(oc["alpha"]["sd"]))
        v["beta_off"] = pm.Normal("beta_off", 0.0, float(oc["beta_sd"]),
                                  shape=len(spec.descriptors_of(spec.off_cycle)))  # fmt: skip


def log_ndtr(x: Any) -> Any:
    """log Φ(x), stable in both tails, from ops that have JAX translations (PyMC's own Normal
    log-CDF uses erfcx, which does not without TensorFlow Probability)."""
    x = pt.as_tensor(x)
    # far left tail (x < -20): asymptotic series; the next term is below 1e-8 there
    safe = pt.minimum(x, -20.0)
    tail = (-0.5 * safe**2 - 0.5 * np.log(2 * np.pi) - pt.log(-safe)
            + pt.log1p(-1.0 / safe**2 + 3.0 / safe**4 - 15.0 / safe**6))  # fmt: skip
    # -20 <= x <= 0: erfc is accurate in float64; x > 0: log1p of the small upper tail
    mid = pt.clip(x, -20.0, 0.0)
    body = pt.log(0.5 * pt.erfc(-mid / np.sqrt(2.0)))
    pos = pt.maximum(x, 0.0)
    upper = pt.log1p(-0.5 * pt.erfc(pos / np.sqrt(2.0)))
    return pt.switch(x < -20.0, tail, pt.switch(x <= 0.0, body, upper))


def pointwise_log_likelihood(y: np.ndarray, mu: Any, sigma_abs: Any, sigma_rel: Any,
                             lod: float, robust: bool = False, *, y_low: float, y_high: float,
                             censor_high: float | None, form: str = AFFINE) -> Any:  # fmt: skip
    """Censored likelihood of Section 6.2, one term per row. The reporting convention comes
    from the configuration's measurement (D-056): a value at or below ``y_low`` is below the
    detection limit ``lod``; a value at or above ``y_high`` is saturated, right-censored at
    ``censor_high`` (no right-censoring when that is None).

    Under the bounded noise form (D-075) the censoring matches ``measure()``: every value below
    ``lod`` is censored there (not only exact zeros, whose event overlapped the density of the
    readings in (0, lod]), and every value at or above ``censor_high`` is right-censored."""
    sigma = noise_sd(mu, sigma_abs, sigma_rel, form, y_high)
    if form == BOUNDED:
        low = y < lod
        high = (y >= censor_high) if censor_high is not None else np.zeros(len(y), dtype=bool)
    else:
        low = y <= y_low
        high = (y >= y_high) if censor_high is not None else np.zeros(len(y), dtype=bool)
    zero, top = np.flatnonzero(low), np.flatnonzero(high & ~low)
    mid = np.flatnonzero(~low & ~high)
    out = pt.zeros(len(y))
    if zero.size:
        out = pt.set_subtensor(out[zero], log_ndtr((lod - mu[zero]) / sigma[zero]))
    if top.size:
        out = pt.set_subtensor(out[top], log_ndtr((mu[top] - censor_high) / sigma[top]))
    if mid.size:
        dist = (pm.StudentT.dist(nu=4, mu=mu[mid], sigma=sigma[mid]) if robust
                else pm.Normal.dist(mu[mid], sigma[mid]))  # fmt: skip
        out = pt.set_subtensor(out[mid], pm.logp(dist, y[mid]))
    return out


def log_likelihood(y: np.ndarray, mu: Any, sigma_abs: Any, sigma_rel: Any, lod: float,
                   robust: bool = False, *, y_low: float, y_high: float,
                   censor_high: float | None, form: str = AFFINE) -> Any:  # fmt: skip
    """Censored likelihood of Section 6.2, summed over the rows."""
    return pt.sum(pointwise_log_likelihood(y, mu, sigma_abs, sigma_rel, lod, robust,
                                           y_low=y_low, y_high=y_high, censor_high=censor_high,
                                           form=form))  # fmt: skip


def _residual_tau(spec: ModelSpec, draw: dict[str, np.ndarray]) -> dict[str, float]:
    """Each structured residual's scale, keyed by factor or "a×b" (WorldParams.residual_tau)."""
    out = {f: float(draw[f"tau_{f}"]) for f in spec.residual_levels}
    out.update({f"{a}×{b}": float(draw[f"tau_{a}_{b}"]) for a, b in spec.residual_pairs})
    return out


def world_params(spec: ModelSpec, draw: dict[str, np.ndarray]) -> WorldParams:
    """One draw (variable name -> value) as the parameters a World evaluates."""
    import jax.numpy as jnp

    p = len(spec.processes)
    targets = [spec.pidx("cat")] + ([spec.pidx("side")] if spec.residual_on_side else [])
    level_effects = {}
    for f in spec.residual_levels:
        eff = np.zeros((spec.n_levels[f], p))
        for j in targets:
            eff[:, j] = float(draw[f"tau_{f}"]) * np.asarray(draw[f"re_{f}"])
            if f"gp_{f}" in draw:  # change 6a
                eff[:, j] += np.asarray(draw[f"gp_{f}"])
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
    extra = tuple(
        GateParams(g[0], float(draw[f"gate_theta_{i}"]), float(draw[f"gate_width_{i}"]), g[1], g[2])
        for i, g in enumerate(spec.extra_gates, start=1)
    )
    order = np.asarray(draw["order"]) if spec.has_order else np.zeros(p)
    pairs = spec.matching_pairs()
    gamma = np.zeros((p, len(pairs)))
    if len(pairs):
        gamma[spec.pidx("cat")] = np.asarray(draw["gamma"])
    off = None
    if spec.off_cycle is not None:
        beta_off = tuple(float(x) for x in np.atleast_1d(draw["beta_off"]))
        off = (spec.off_cycle, float(draw["alpha_off"]), beta_off)
    return WorldParams(
        processes=spec.processes,
        lfer=LFER(
            alpha=jnp.asarray(draw["alpha"]),
            beta=jnp.asarray(draw["beta"]),
            gamma=jnp.asarray(gamma),
            order=jnp.asarray(order),
            energy=jnp.asarray(draw["energy"] if spec.has_temperature else np.zeros(p)),
        ),
        pairs=pairs,
        gate=gate,
        level_effects=level_effects,
        pair_effects=pair_effects,
        residual_tau=_residual_tau(spec, draw),
        noise=NoiseParams(
            float(noise_pair(draw, spec.noise_form)[0]),
            float(noise_pair(draw, spec.noise_form)[1]),
            lod=spec.lod,
            y_max=spec.y_high,
            form=spec.noise_form,
        ),
        t_ref_c=spec.t_ref_c,
        c_ref=spec.c_ref,
        time_h=spec.t_rxn_h,
        family=spec.family,
        binding={k: float(draw[k]) for k in BINDING} if spec.family == "t2_ode" else {},
        a0_m=spec.a0_m,
        b_equiv=spec.b_equiv,
        kappa0=float(np.exp(draw["ln_kappa"])) if spec.product_inhibition else None,
        off_cycle=off,
        template=spec.template,
        extra_gates=extra,
        ln_k_act=float(draw["alpha_act"]) if spec.activation else None,
        ln_k_dec2_c0=float(draw["alpha_dec2"]) if spec.deactivation_2nd else None,
        loading_ref=spec.loading_ref,
    )
