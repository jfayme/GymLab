"""The PyMC model of the formulation world (EXECUTION_PLAN.md, Sections 6 and 8.3; P2.3).

The rate law is ``kinetics.formulation`` (shared with the worlds). The components, their
bounds and roles come from the chemistry's configuration and the ``t6`` block of its priors file
(D-056); for the HER world, ``configs/priors/her_photocatalysis.yaml``:

- H_base, the H₂ of the baseline formulation (log-normal, literature-centred; D-041);
- δ_SC, the SC batch's log offset (only when SC rows are fitted);
- the cysteine and silicic-acid pKa values (Normal(table value, sd));
- ω, the protonated thiol's relative donor activity, and K_Q, the donor saturation constant;
- a, P10's absorbance per g/L;
- θ, sparse pairwise interactions on ln(rate) over standardised amounts (regularised horseshoe,
  p₀ = 2 of 45 pairs), when ``pairwise`` is on;
- σ_abs and σ_rel (log-normal). Zeros are left-censored at the detection limit ℓ (µmol).

Pairwise terms act on amounts scaled to the design range, x = amount / upper bound in [0, 1]
(the configuration's ranges: P10 5 mg, liquids 5 mL), so an interaction acts only where both are
present (D-043).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from pytensor.gradient import disconnected_grad

from gymlab.calibrate.model import pointwise_log_likelihood
from gymlab.calibrate.priors import PRIORS
from gymlab.config.loader import read_yaml
from gymlab.kinetics.formulation import concentration_keys, parameter_names, relative_rate

CHEMISTRY = "her_photocatalysis"  # the formulation world implemented so far


@dataclass(frozen=True)
class T6Spec:
    """One formulation chemistry: its amount factors with their upper bounds, and the roles."""

    chemistry: str
    amounts: list[str]
    upper: np.ndarray
    roles: dict[str, Any]
    priors: dict[str, Any]

    @classmethod
    def load(cls, chemistry: str = CHEMISTRY) -> T6Spec:
        from gymlab.config import load_config

        cfg = load_config(PRIORS.parent / "chemistry" / f"{chemistry}.yaml")
        pr = read_yaml(PRIORS / f"{chemistry}.yaml")
        amounts = [n for n, f in cfg.factors.items() if f.role == "amount"]
        missing = [n for n in amounts if cfg.factors[n].range is None]
        if missing:
            raise ValueError(f"{chemistry}: amount factors without a range: {missing}")
        upper = np.array([float(cfg.factors[n].range[1]) for n in amounts])  # type: ignore[index]
        if "t6" not in pr:
            raise ValueError(f"{chemistry}: the priors file has no t6 roles block")
        return cls(chemistry, amounts, upper, pr["t6"], pr)

    @property
    def conc_keys(self) -> list[str]:
        return concentration_keys(self.roles)

    @property
    def pairs(self) -> list[tuple[int, int]]:
        return list(itertools.combinations(range(len(self.amounts)), 2))


@dataclass(frozen=True)
class FormulationData:
    """Designs as the model needs them: vial concentrations, standardised amounts, SC flags."""

    conc: dict[str, np.ndarray]
    z: np.ndarray  # (D, n_amounts) amounts / upper bound
    is_sc: np.ndarray  # (D,) bool

    @property
    def n(self) -> int:
        return len(self.is_sc)


@dataclass(frozen=True)
class Standardiser:
    """Amounts scaled to the design range from the configuration's bounds (no data statistics)."""

    spec: T6Spec

    @classmethod
    def from_bounds(cls, spec: T6Spec | None = None) -> Standardiser:
        return cls(spec or T6Spec.load())

    @property
    def upper(self) -> np.ndarray:
        return self.spec.upper

    def encode(self, designs: pd.DataFrame) -> FormulationData:
        from gymlab.data.hypbo import vial_concentrations  # the data set's stock solutions

        v = vial_concentrations(designs)
        z = np.clip(designs[self.spec.amounts].to_numpy(dtype=float), 0.0, None) / self.upper
        sc = (designs["batch"] == "SC").to_numpy() if "batch" in designs else np.zeros(len(z), bool)
        return FormulationData({k: v[k].to_numpy(dtype=float) for k in self.spec.conc_keys}, z, sc)


def baseline_design(spec: T6Spec) -> dict[str, np.ndarray]:
    """The baseline recipe's vial concentrations (the priors file's ``t6.baseline``); every
    other concentration is zero."""
    base = spec.roles["baseline"]
    return {k: np.array([float(base.get(k, 0.0))]) for k in spec.conc_keys}


def mean_h2(d: FormulationData, v: dict[str, Any], xp: Any, stop_gradient: Any,
            pairwise: bool, spec: T6Spec | None = None) -> Any:  # fmt: skip
    """μ (µmol H₂) for designs ``d`` and parameters ``v`` (either backend)."""
    spec = spec or T6Spec.load()
    p = {k: v[k] for k in parameter_names(spec.roles)}
    as_t = xp.as_tensor if hasattr(xp, "as_tensor") else xp.asarray
    conc = {k: as_t(x) for k, x in d.conc.items()}
    r, _ = relative_rate(conc, p, xp, stop_gradient, spec.roles)
    base = {k: as_t(x) for k, x in baseline_design(spec).items()}
    r0, _ = relative_rate(base, p, xp, stop_gradient, spec.roles)
    log_mu = xp.log(v["H_base"]) + xp.log(r) - xp.log(r0[0])
    if pairwise:
        prod = np.stack([d.z[:, i] * d.z[:, j] for i, j in spec.pairs], axis=1)
        log_mu = log_mu + xp.dot(prod, v["theta"])
    if d.is_sc.any():
        log_mu = log_mu + v["sc_offset"] * d.is_sc
    return xp.exp(log_mu)


def build_model(
    d: FormulationData,
    y: np.ndarray | None = None,
    pairwise: bool = False,
    pool: FormulationData | None = None,
    pointwise: bool = False,
    spec: T6Spec | None = None,
) -> pm.Model:
    spec = spec or T6Spec.load()
    pr = spec.priors
    with pm.Model() as model:
        v: dict[str, Any] = {}
        s = pr["scale"]
        v["H_base"] = pm.LogNormal(
            "H_base", s["baseline_umol"]["log_mu"], s["baseline_umol"]["log_sd"]
        )
        if d.is_sc.any() or (pool is not None and pool.is_sc.any()):
            v["sc_offset"] = pm.Normal("sc_offset", s["sc_offset"]["mu"], s["sc_offset"]["sd"])
        ab = pr["acid_base"]
        for system, role in spec.roles["acid_systems"].items():  # one pKa vector per system
            name = role["parameter"]
            v[name] = pm.Normal(name, [x["mu"] for x in ab[system]["pka"]],
                                [x["sd"] for x in ab[system]["pka"]])  # fmt: skip
        dn = pr["donor"]
        v["omega"] = pm.LogNormal("omega", dn["protonated_activity"]["log_mu"],
                                  dn["protonated_activity"]["log_sd"])  # fmt: skip
        v["K_Q"] = pm.LogNormal("K_Q", dn["saturation_M"]["log_mu"], dn["saturation_M"]["log_sd"])
        absorber = spec.roles["absorber"]
        lt = pr
        for key in absorber["prior"]:
            lt = lt[key]
        v[absorber["parameter"]] = pm.LogNormal(absorber["parameter"], lt["log_mu"], lt["log_sd"])
        if pairwise:
            hs = pr["pairwise"]
            q = len(spec.pairs)
            n_obs = len(y) if y is not None else 50
            tau0 = float(hs["p0"]) / (q - float(hs["p0"])) / np.sqrt(n_obs)
            tau = pm.HalfCauchy("theta_tau", tau0)
            lam = pm.HalfCauchy("theta_lambda", 1.0, shape=q)
            df, sc = float(hs["slab_df"]), float(hs["slab_scale"])
            c2 = pm.InverseGamma("theta_c2", df / 2.0, df * sc**2 / 2.0)
            lam_t = pt.sqrt(c2 * lam**2 / (c2 + tau**2 * lam**2))
            v["theta"] = pm.Deterministic(
                "theta", tau * lam_t * pm.Normal("theta_raw", 0, 1, shape=q)
            )
        n = pr["noise"]
        sa = pm.LogNormal(
            "sigma_abs", n["sigma_abs_lognormal"]["log_mu"], n["sigma_abs_lognormal"]["log_sd"]
        )
        sr = pm.LogNormal(
            "sigma_rel", n["sigma_rel_lognormal"]["log_mu"], n["sigma_rel_lognormal"]["log_sd"]
        )
        for system, role in spec.roles["acid_systems"].items():
            name = role["parameter"]
            v[name] = [v[name][i] for i in range(len(ab[system]["pka"]))]
        if pool is not None:
            pm.Deterministic("mu_pool", mean_h2(pool, v, pt, disconnected_grad, pairwise, spec))
        if y is not None:
            mu = mean_h2(d, v, pt, disconnected_grad, pairwise, spec)
            pm.Deterministic("mu", mu)
            ll = pointwise_log_likelihood(np.asarray(y, float), mu, sa, sr, float(n["lod"]),
                                          y_low=0.0, y_high=float("inf"),
                                          censor_high=None)  # fmt: skip
            if pointwise:
                pm.Deterministic("loglik", ll)
            pm.Potential("likelihood", pt.sum(ll))
    return model
