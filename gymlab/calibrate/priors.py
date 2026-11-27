"""Priors of the reduced-form catalysis model (Section 6.4; Appendix A).

Read from ``configs/priors/<chemistry>.yaml``. Each prior carries its rationale. The same
specification feeds the world sampler (prior draws, before calibration), the prior
predictive check and the PyMC model (P1.4).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from gymlab.config.loader import read_yaml

ROOT = Path(__file__).resolve().parents[2]
PRIORS = ROOT / "configs" / "priors"
PROCESSES = ("cat", "side", "dec")


@dataclass(frozen=True)
class PriorSpec:
    raw: dict[str, Any]

    @property
    def t_rxn_h(self) -> float:
        return float(self.raw["t_rxn_h"])

    def alpha(self, process: str) -> dict[str, Any]:
        return dict(self.raw["alpha"][process])

    @property
    def beta_sd(self) -> float:
        return float(self.raw["beta"]["sd"])

    @property
    def has_order(self) -> bool:
        """False when the chemistry has no concentration factor (``order: none``)."""
        return isinstance(self.raw.get("order"), dict)

    def order(self, process: str) -> tuple[float, float]:
        p = self.raw["order"][process]
        return float(p["mu"]), float(p["sd"])

    def binding(self) -> dict[str, tuple[float, float]]:
        """Log-normal priors of binding constants (T2): name -> (log mu, log sd)."""
        return {k: (float(v["log_mu"]), float(v["log_sd"]))
                for k, v in self.raw.get("binding", {}).items()}  # fmt: skip

    def energy(self, process: str) -> tuple[float, float]:
        p = self.raw["energy"][process]
        return float(p["mu"]), float(p["sd"])

    @property
    def energy_bounds(self) -> tuple[float, float]:
        lo, hi = self.raw["energy"]["bounds"]
        return float(lo), float(hi)

    @property
    def gate_theta(self) -> tuple[float, float]:
        g = self.raw["gate"]["theta"]
        return float(g["mu"]), float(g["sd"])

    @property
    def gate_width(self) -> tuple[float, float]:
        g = self.raw["gate"]["width"]
        return float(g["offset"]), float(g["halfnormal_sd"])

    def structure(self, option: str) -> dict[str, Any]:
        """Priors of a structural option compared in P1.6 (``structure:`` in the priors file)."""
        try:
            return dict(self.raw["structure"][option])
        except KeyError as e:
            chem = self.raw.get("chemistry")
            raise KeyError(f"{chem}: no prior for structure option {option!r}") from e

    @property
    def tau_sd(self) -> float:
        return float(self.raw["random_effects"]["tau_halfnormal_sd"])

    @property
    def noise(self) -> dict[str, float]:
        """lod, and for each of sigma_abs and sigma_rel either a HalfNormal sd
        (``<name>_halfnormal_sd``) or log-normal parameters (``<name>_log_mu``, ``_log_sd``)."""
        n = self.raw["noise"]
        out = {"lod": float(n["lod"])}
        if n.get("form") == "bounded":  # σ_tot log-normal, w beta (D-075)
            out["sigma_tot_log_mu"] = float(n["sigma_tot_lognormal"]["log_mu"])
            out["sigma_tot_log_sd"] = float(n["sigma_tot_lognormal"]["log_sd"])
            out["noise_w_a"] = float(n["noise_w_beta"]["a"])
            out["noise_w_b"] = float(n["noise_w_beta"]["b"])
            return out
        for name in ("sigma_abs", "sigma_rel"):
            if f"{name}_lognormal" in n:
                out[f"{name}_log_mu"] = float(n[f"{name}_lognormal"]["log_mu"])
                out[f"{name}_log_sd"] = float(n[f"{name}_lognormal"]["log_sd"])
            else:
                out[f"{name}_halfnormal_sd"] = float(n[f"{name}_halfnormal_sd"])
        return out


def load_priors(chemistry: str, directory: Path = PRIORS) -> PriorSpec:
    raw = read_yaml(directory / f"{chemistry}.yaml")
    if raw.get("chemistry") != chemistry:
        raise ValueError(f"priors file is for {raw.get('chemistry')!r}, not {chemistry!r}")
    for section in ("alpha", "beta", "energy", "gate", "random_effects", "noise"):
        if section not in raw:
            raise ValueError(f"priors for {chemistry}: missing section {section!r}")
    return PriorSpec(raw)


def truncated_normal(rng: np.random.Generator, mu: float, sd: float, lo: float, hi: float) -> float:
    """Rejection sampling; fine for the mild truncation used here."""
    for _ in range(10_000):
        x = rng.normal(mu, sd)
        if lo <= x <= hi:
            return float(x)
    raise RuntimeError("truncated normal: acceptance too low")


LIFECYCLE = ("act", "dec", "dec2")  # catalyst activation and deactivation processes


def process_descriptors(config: Any, beta_raw: dict[str, Any],
                        names: tuple[str, ...]) -> dict[str, list[str]]:  # fmt: skip
    """The descriptors each process's slopes may use (D-051).

    An explicit list under ``beta.process_descriptors`` in the priors file wins. Otherwise a
    catalyst-lifecycle process (activation, deactivation) uses the descriptors of the components
    the configuration marks ``catalyst: true``, and every other process uses all descriptors.
    The reason is general, not specific to one reaction: with endpoint yields at a fixed time,
    a lifecycle rate enters the yield only through the catalyst's effective lifetime, so slopes
    on every descriptor form ridges with the turnover slopes (D-036). Decomposition chemistry
    (ligand loss, metal aggregation) lives mainly in the catalyst complex. A chemistry where
    another component is known to kill the catalyst lists it explicitly, with a reason.
    """
    out = {k: list(v) for k, v in beta_raw.get("process_descriptors", {}).items()}
    marked = {name for name, f in config.factors.items() if getattr(f, "catalyst", False)}
    cat = [n for n in names if n.split(".")[0] in marked]
    if cat:
        for proc in config.processes:
            if proc in LIFECYCLE and proc not in out:
                out[proc] = cat
    return out


TIME_UNITS_H = {"h": 1.0, "min": 1.0 / 60.0, "s": 1.0 / 3600.0}


def reaction_time_h(config: Any, priors_raw: dict[str, Any]) -> float:
    """The fixed reaction time (h): the configuration's fixed condition with ``quantity: time``,
    which carries its source (D-056). A priors file may still state ``t_rxn_h``; then the two
    must agree. Chemistries with time as a factor never use it."""
    fixed = config.fixed_for("time")
    from_cfg = None
    if fixed is not None:
        unit = fixed.unit or "h"
        if unit not in TIME_UNITS_H or not isinstance(fixed.value, int | float):
            raise ValueError(f"reaction time {fixed.value!r} {unit!r}: a number in h, min or s")
        from_cfg = float(fixed.value) * TIME_UNITS_H[unit]
    from_priors = priors_raw.get("t_rxn_h")
    if (
        from_cfg is not None
        and from_priors is not None
        and abs(from_cfg - float(from_priors)) > 1e-9
    ):
        raise ValueError(f"reaction time: configuration {from_cfg} h, priors {from_priors} h")
    if from_cfg is not None:
        return from_cfg
    if from_priors is not None:
        return float(from_priors)
    raise ValueError("no reaction time: add a fixed condition with quantity: time")


def detection_limit(config: Any, priors_raw: dict[str, Any]) -> float:
    """One detection limit (D-056): ``measurement.censor_low``; a priors file's ``noise.lod``
    must agree with it, and is used only when the configuration states none."""
    c = config.measurement.censor_low
    p = priors_raw.get("noise", {}).get("lod")
    if c is not None and p is not None and abs(float(c) - float(p)) > 1e-12:
        raise ValueError(f"detection limit: configuration {c}, priors {p}")
    if c is None and p is None:
        raise ValueError("no detection limit: set measurement.censor_low")
    return float(c if c is not None else p)


def t2_amounts(config: Any, priors_raw: dict[str, Any]) -> tuple[float | None, float | None]:
    """Initial substrate A (M) and B/A equivalents for the T2 templates, from the fixed
    conditions the priors file names (``structure.template_T2``: ``a0_from``, ``b_equiv_from``;
    defaults ``substrate_a_M`` and ``substrate_b_equiv``). Missing values are None, and the T2
    code refuses them, instead of falling back on another chemistry's numbers (D-056)."""
    t2 = priors_raw.get("structure", {}).get("template_T2", {})

    def value(key: str) -> float | None:
        v = config.fixed.get(key)
        return float(v.value) if v is not None and isinstance(v.value, int | float) else None

    return (value(str(t2.get("a0_from", "substrate_a_M"))),
            value(str(t2.get("b_equiv_from", "substrate_b_equiv"))))  # fmt: skip
