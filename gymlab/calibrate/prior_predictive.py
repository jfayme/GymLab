"""Prior predictive check before any fit (EXECUTION_PLAN.md, Section 6.4).

    uv run python -m gymlab.calibrate.prior_predictive --draws 500

Simulates measured yields over the full candidate pool from the priors and the chemistry
(descriptors) alone. No outcome data are read.

The requirements are universal (D-051). Section 6.4's original criteria fixed where the yield
distribution must lie (5–60% zero-like, at most 5% of designs above 99%, pooled over draws), so
a chemistry whose real screen is mostly dead would fail with correct priors. A prior predictive
check should rule out absurd data, not reproduce one data set. Each prior draw is a possible
world, and the check asks three things of the set of draws:

- **few dead worlds**: at most 10% of draws have ≥ 95% of designs inactive (true yield < 10%,
  the Sigman y-cut of D-047), a screen with nothing to find;
- **few saturated worlds**: at most 10% of draws have ≥ 50% of designs above 99%, a screen
  with nothing to optimise;
- **open about sparsity**: real screens range from well distributed to heavily skewed (Haas,
  Kalyani and Sigman, Sci. Adv. 2025, p. 2, Fig. 1B), so before seeing data the prior must
  allow both: across draws, the 10th percentile of the inactive share is ≤ 25% and the 90th
  percentile is ≥ 50%.

The limits are conventions about what makes a screening task degenerate, set before any data;
a chemistry may override them under ``prior_predictive`` in its priors file, with a reason.
Section 6.4's statistics are still reported, as information.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261125
DEFAULT = "shields_direct_arylation"
Y_CUT_FRACTION = 0.10  # inactive below 10% of the reported range (10% yield; D-047, D-056)
SATURATION_FRACTION = 0.99  # saturated above 99% of it
RULES = {
    "dead_share": 0.95,  # a draw is dead if at least this share of designs is inactive
    "dead_draws_max": 0.10,
    "saturated_share": 0.50,  # a draw is saturated if at least this share is above 99%
    "saturated_draws_max": 0.10,
    "open_low_max": 0.25,  # 10th percentile over draws of the inactive share
    "open_high_min": 0.50,  # 90th percentile over draws of the inactive share
}


def priors_sha256(chemistry: str = DEFAULT) -> str:
    """SHA-256 of the priors file with line endings normalised, so a Windows and a Linux
    checkout agree (as ``descriptors.lookup.table_sha256``; D-077). Before version 3 the raw
    Windows bytes were hashed: version 2's c412302db220… is 2e70c5ba5d19… normalised."""
    from gymlab.descriptors.lookup import table_sha256

    return table_sha256((ROOT / "configs" / "priors" / f"{chemistry}.yaml").read_bytes())


def report_path(chemistry: str) -> Path:
    return ROOT / "reports" / f"phase1_prior_predictive_{chemistry}.md"


@dataclass(frozen=True)
class PriorPredictive:
    zero_share: np.ndarray  # per draw
    above_99_share: np.ndarray  # per draw
    inactive_share: np.ndarray  # per draw: true yield < Y_CUT
    pooled_zero_share: float
    pooled_above_99_share: float
    q01: float
    q99: float
    n_draws: int
    n_designs: int
    rules: dict[str, float]

    @property
    def dead_draws(self) -> float:
        return float(np.mean(self.inactive_share >= self.rules["dead_share"]))

    @property
    def saturated_draws(self) -> float:
        return float(np.mean(self.above_99_share >= self.rules["saturated_share"]))

    @property
    def inactive_q10_q90(self) -> tuple[float, float]:
        return (float(np.quantile(self.inactive_share, 0.1)),
                float(np.quantile(self.inactive_share, 0.9)))  # fmt: skip

    @property
    def checks(self) -> dict[str, bool]:
        lo, hi = self.inactive_q10_q90
        r = self.rules
        return {
            "few dead worlds": self.dead_draws <= r["dead_draws_max"],
            "few saturated worlds": self.saturated_draws <= r["saturated_draws_max"],
            "open about sparsity": lo <= r["open_low_max"] and hi >= r["open_high_min"],
        }

    @property
    def passed(self) -> bool:
        return all(self.checks.values())


def simulate(mu: np.ndarray, sigma_abs: np.ndarray, sigma_rel: np.ndarray, lod: float,
             rng: np.random.Generator, rules: dict[str, float] | None = None,
             scale: tuple[float, float] = (0.0, 100.0),
             form: str = "affine") -> PriorPredictive:  # fmt: skip
    """mu: (S, D) true yields per draw; noise per draw; measured y clipped to [0, 100]."""
    if not np.isfinite(mu).all():
        raise ValueError(
            f"{int((~np.isfinite(mu)).sum())} prior yields are not finite (failed solves)"
        )
    from gymlab.calibrate.noise import sd as noise_sd

    lo, hi = scale
    sigma = noise_sd(mu, sigma_abs[:, None], sigma_rel[:, None], form, hi)
    y = np.clip(mu + rng.normal(size=mu.shape) * sigma, lo, hi)
    zero = y < lod
    top = y > lo + SATURATION_FRACTION * (hi - lo)
    y_cut = lo + Y_CUT_FRACTION * (hi - lo)
    return PriorPredictive(
        zero_share=zero.mean(axis=1), above_99_share=top.mean(axis=1),
        inactive_share=(mu < y_cut).mean(axis=1),
        pooled_zero_share=float(zero.mean()), pooled_above_99_share=float(top.mean()),
        q01=float(np.quantile(y, 0.01)), q99=float(np.quantile(y, 0.99)),
        n_draws=mu.shape[0], n_designs=mu.shape[1], rules={**RULES, **(rules or {})},
    )  # fmt: skip


def run(draws: int, seed: int, chemistry: str = DEFAULT) -> PriorPredictive:
    import pymc as pm

    from gymlab.calibrate.model import build_model, model_spec
    from gymlab.calibrate.priors import load_priors
    from gymlab.config import load_config
    from gymlab.worlds.design import candidate_pool
    from gymlab.worlds.sampler import default_encoder

    cfg = load_config(ROOT / "configs" / "chemistry" / f"{chemistry}.yaml")
    priors = load_priors(cfg.chemistry)
    enc = default_encoder(cfg)
    pool = enc.encode(candidate_pool(cfg))
    spec = model_spec(cfg, enc, priors)
    with build_model(spec, priors, pool, pool=pool):
        idata = pm.sample_prior_predictive(draws=draws, random_seed=seed)
    pri = idata.prior
    mu = pri["mu_pool"].values[0]
    own = {k: float(v) for k, v in priors.raw.get("prior_predictive", {}).items() if k in RULES}
    from gymlab.calibrate.noise import names as noise_names

    first, second = noise_names(spec.noise_form)
    return simulate(mu, pri[first].values[0], pri[second].values[0], spec.lod,
                    np.random.default_rng(seed), own, cfg.measurement.scale(),
                    spec.noise_form)  # fmt: skip


def report(pp: PriorPredictive, seed: int, chemistry: str = DEFAULT) -> str:
    def mark(name: str) -> str:
        return "yes" if pp.checks[name] else "**no**"

    def rng10_90(x: np.ndarray) -> str:
        return f"{100 * np.quantile(x, 0.1):.1f}–{100 * np.quantile(x, 0.9):.1f}%"

    lo, hi = pp.inactive_q10_q90
    r = pp.rules

    lines = [
        "# Prior predictive check (P1.4)",
        "",
        f"Generated by `uv run python -m gymlab.calibrate.prior_predictive --config {chemistry}`; "
        f"do not edit by hand. Priors: `configs/priors/{chemistry}.yaml`. "
        f"No outcome data were read. {pp.n_draws} prior draws × {pp.n_designs} designs "
        f"(full candidate pool), seed {seed}, measured with each draw's noise.",
        "",
        f"Priors file SHA-256: `{priors_sha256(chemistry)}` "
        "(tests/test_calibrate_model.py checks that this report was regenerated after any "
        "change to the priors).",
        "",
        "Universal requirements (D-051). A draw is one possible world; inactive means true "
        f"value below {100 * Y_CUT_FRACTION:g}% of the reported range (10% yield).",
        "",
        "| Requirement | Limit | Result | Pass |",
        "| --- | --- | --- | --- |",
        f"| Few dead worlds (≥ {100 * r['dead_share']:g}% of designs inactive) "
        f"| ≤ {100 * r['dead_draws_max']:g}% of draws | {100 * pp.dead_draws:.1f}% "
        f"| {mark('few dead worlds')} |",
        f"| Few saturated worlds (≥ {100 * r['saturated_share']:g}% of designs above 99%) "
        f"| ≤ {100 * r['saturated_draws_max']:g}% of draws | {100 * pp.saturated_draws:.1f}% "
        f"| {mark('few saturated worlds')} |",
        f"| Open about sparsity: inactive share over draws, 10th and 90th percentiles "
        f"| ≤ {100 * r['open_low_max']:g}% and ≥ {100 * r['open_high_min']:g}% "
        f"| {100 * lo:.1f}% and {100 * hi:.1f}% | {mark('open about sparsity')} |",
        "",
        "Section 6.4's original statistics, for information (no longer pass rules, D-051):",
        "",
        "| Statistic | Pooled | Over draws (10–90%) |",
        "| --- | --- | --- |",
        f"| Zero-like share (< ℓ = 1%), was required in [5%, 60%] | "
        f"{100 * pp.pooled_zero_share:.1f}% | {rng10_90(pp.zero_share)} |",
        f"| 1st and 99th percentiles of measured yield | {pp.q01:.1f}% / {pp.q99:.1f}% | — |",
        f"| Share above 99%, was required ≤ 5% | {100 * pp.pooled_above_99_share:.2f}% "
        f"| {rng10_90(pp.above_99_share)} |",
        "",
        f"**Overall: {'PASS' if pp.passed else 'FAIL'}.**",
        "",
        "History: Appendix A's starting priors failed the third requirement (11.0% of designs "
        "above 99%, 300 draws). The cause was selectivity: with independent turnover and side "
        "slopes, near-quantitative designs had k_cat/(k_cat + k_side) ≈ 0.999. The side "
        "slopes are now centred on the turnover slopes, β_side ~ Normal(β_cat, 0.375), "
        "because both pathways share the intermediate (Section 5.1; docs/decisions.md, D-034). "
        "The centring stays for its mechanistic reason; since D-051 the 5% limit is reported "
        "for information only.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.calibrate.prior_predictive")
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--config", default=DEFAULT)
    args = parser.parse_args(argv)
    pp = run(args.draws, args.seed, args.config)
    text = report(pp, args.seed, args.config)
    if args.config != DEFAULT:  # the history note is about the Shields priors
        text = text.split("History:")[0].rstrip() + chr(10)
    report_path(args.config).write_text(text, encoding="utf-8")
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    print(text)
    return 0 if pp.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
