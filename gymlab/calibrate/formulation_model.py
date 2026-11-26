"""The PyMC model of the formulation world (EXECUTION_PLAN.md, Sections 6 and 8.3; P2.3).

The rate law is ``kinetics.formulation`` (shared with the worlds). Parameters and their priors
come from ``configs/priors/her_photocatalysis.yaml``:

- H_base, the H₂ of the baseline formulation (log-normal, literature-centred; D-041);
- δ_SC, the SC batch's log offset (only when SC rows are fitted);
- the cysteine and silicic-acid pKa values (Normal(table value, sd));
- ω, the protonated thiol's relative donor activity, and K_Q, the donor saturation constant;
- a, P10's absorbance per g/L;
- θ, sparse pairwise interactions on ln(rate) over standardised amounts (regularised horseshoe,
  p₀ = 2 of 45 pairs), when ``pairwise`` is on;
- σ_abs and σ_rel (log-normal). Zeros are left-censored at the detection limit ℓ (µmol).

Pairwise terms act on amounts scaled to the design range, x = amount / upper bound in [0, 1]
(P10 5 mg, liquids 5 mL; HypBO's bounds), so an interaction acts only where both components are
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
from gymlab.kinetics.formulation import relative_rate

AMOUNTS = ["p10", "acid_red_87", "methylene_blue", "rhodamine_b", "l_cysteine", "naoh",
           "sodium_silicate", "nacl", "pvp", "sds"]  # fmt: skip
CONC = ["p10_gL", "l_cysteine_M", "naoh_M", "sodium_silicate_M"]


@dataclass(frozen=True)
class FormulationData:
    """Designs as the model needs them: vial concentrations, standardised amounts, SC flags."""

    conc: dict[str, np.ndarray]
    z: np.ndarray  # (D, 10) amounts / upper bound
    is_sc: np.ndarray  # (D,) bool

    @property
    def n(self) -> int:
        return len(self.is_sc)


UPPER = np.array([5.0] * len(AMOUNTS))  # P10 up to 5 mg, every liquid up to 5 mL


@dataclass(frozen=True)
class Standardiser:
    """Amounts scaled to the design range (no data statistics)."""

    upper: np.ndarray

    @classmethod
    def from_bounds(cls) -> Standardiser:
        return cls(UPPER.copy())

    def encode(self, designs: pd.DataFrame) -> FormulationData:
        from gymlab.data.hypbo import vial_concentrations

        v = vial_concentrations(designs)
        z = np.clip(designs[AMOUNTS].to_numpy(dtype=float), 0.0, None) / self.upper
        sc = (designs["batch"] == "SC").to_numpy() if "batch" in designs else np.zeros(len(z), bool)
        return FormulationData({k: v[k].to_numpy(dtype=float) for k in CONC}, z, sc)


def baseline_design(cysteine_m: float = 0.0805) -> dict[str, np.ndarray]:
    """The baseline controls: 5 mg P10 in 5 mL with L-cysteine only (median control input,
    0.0805 M; inputs only)."""
    return {"p10_gL": np.array([1.0]), "l_cysteine_M": np.array([cysteine_m]),
            "naoh_M": np.zeros(1), "sodium_silicate_M": np.zeros(1)}  # fmt: skip


PAIRS = list(itertools.combinations(range(len(AMOUNTS)), 2))


def mean_h2(d: FormulationData, v: dict[str, Any], xp: Any, stop_gradient: Any,
            pairwise: bool) -> Any:  # fmt: skip
    """μ (µmol H₂) for designs ``d`` and parameters ``v`` (either backend)."""
    p = {k: v[k] for k in ("pka_cys", "pka_si", "omega", "K_Q", "a_p10")}
    as_t = xp.as_tensor if hasattr(xp, "as_tensor") else xp.asarray
    conc = {k: as_t(x) for k, x in d.conc.items()}
    r, _ = relative_rate(conc, p, xp, stop_gradient)
    r0, _ = relative_rate({k: as_t(x) for k, x in baseline_design().items()}, p, xp, stop_gradient)
    log_mu = xp.log(v["H_base"]) + xp.log(r) - xp.log(r0[0])
    if pairwise:
        prod = np.stack([d.z[:, i] * d.z[:, j] for i, j in PAIRS], axis=1)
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
) -> pm.Model:
    pr = read_yaml(PRIORS / "her_photocatalysis.yaml")
    with pm.Model() as model:
        v: dict[str, Any] = {}
        s = pr["scale"]
        v["H_base"] = pm.LogNormal(
            "H_base", s["baseline_umol"]["log_mu"], s["baseline_umol"]["log_sd"]
        )
        if d.is_sc.any() or (pool is not None and pool.is_sc.any()):
            v["sc_offset"] = pm.Normal("sc_offset", s["sc_offset"]["mu"], s["sc_offset"]["sd"])
        ab = pr["acid_base"]
        v["pka_cys"] = pm.Normal("pka_cys", [x["mu"] for x in ab["cysteine"]["pka"]],
                                 [x["sd"] for x in ab["cysteine"]["pka"]])  # fmt: skip
        v["pka_si"] = pm.Normal("pka_si", [x["mu"] for x in ab["silicate"]["pka"]],
                                [x["sd"] for x in ab["silicate"]["pka"]])  # fmt: skip
        dn = pr["donor"]
        v["omega"] = pm.LogNormal("omega", dn["protonated_activity"]["log_mu"],
                                  dn["protonated_activity"]["log_sd"])  # fmt: skip
        v["K_Q"] = pm.LogNormal("K_Q", dn["saturation_M"]["log_mu"], dn["saturation_M"]["log_sd"])
        lt = pr["light"]["p10_absorbance_per_gL"]
        v["a_p10"] = pm.LogNormal("a_p10", lt["log_mu"], lt["log_sd"])
        if pairwise:
            hs = pr["pairwise"]
            q = len(PAIRS)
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
        v["pka_cys"] = [v["pka_cys"][i] for i in range(3)]
        v["pka_si"] = [v["pka_si"][i] for i in range(2)]
        if pool is not None:
            pm.Deterministic("mu_pool", mean_h2(pool, v, pt, disconnected_grad, pairwise))
        if y is not None:
            mu = mean_h2(d, v, pt, disconnected_grad, pairwise)
            pm.Deterministic("mu", mu)
            ll = pointwise_log_likelihood(np.asarray(y, float), mu, sa, sr, float(n["lod"]))
            if pointwise:
                pm.Deterministic("loglik", ll)
            pm.Potential("likelihood", pt.sum(ll))
    return model
