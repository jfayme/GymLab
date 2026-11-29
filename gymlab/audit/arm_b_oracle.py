"""Arm B's oracle: can the horseshoe find the active ligand descriptors with infinitely many points?

    uv run python -m gymlab.audit.arm_b_oracle run --workers 4
    uv run python -m gymlab.audit.arm_b_oracle report

Arm B's horseshoe grid at 12 ligands selects almost nothing at every n, from 100 to 800 (D-095).
That leaves two explanations: too few points, or a limit that more points cannot lift. The oracle
separates them. For each Arm B world (``data_requirements.world_and_data``), it takes the exact
mean of ln k'_cat over each fitted ligand's designs, the value a fit with infinitely many points
would pin down, and regresses it on the L x 20 ligand descriptors with the same regularised
horseshoe (p0 = 1, slab df 4, scale 1, tau0 = p0 / (q - p0) / sqrt(L); ``calibrate.model``) and
the same selection rule (80% interval excluding zero, at most four; ``calibrate.select``).

Two targets per world:

- **full**: the descriptor part plus every per-ligand correction of the world (Student-t, GP and
  the ligand's averaged pair effects), fitted with a Student-t (nu = 4) likelihood of
  HalfNormal(0.5) scale, the model's correction prior in the limit of infinite n;
- **slopes only**: the planted descriptor part alone, fitted with a normal likelihood.

Two ligand pools: the Shields two-gate domain (80 ligands; Arm B's, D-089) and the whole kraken
catalogue (the Shields and test ligands excluded). L = 12, 24, 48; k = 1, 2, 4, 8; ten seeds; the
low-noise worlds of the n = 400 cells (noise does not enter the exact means).

It is not a strict upper bound (Gemini 4 Neon's review, D-095): it has no GP term and one process
only, so it cannot borrow strength from the side reaction; but it has no observation noise, no
base or solvent slopes and no other nuisance parameter. Simulated worlds only: no real outcome
is read.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import numpy as np

from gymlab.parallel import run_tasks, short_error

os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")  # before PyTensor loads, as the other runners

from gymlab.audit import data_requirements as dr

STAGE = "oracle"
OUT = dr.OUT / STAGE
REPORT = dr.ROOT / "reports" / "phase1_data_requirements_oracle.md"
L_VALUES = (12, 24, 48)
POOLS = ("domain", "catalogue")
P0 = 1.0
STUDENT_NU = 4.0  # the ligand corrections' tail (priors file, random_effects.heavy_tail)
CORRECTION_SD = 0.5  # their HalfNormal scale (random_effects.tau_halfnormal_sd)
WARMUP, SAMPLES, CHAINS = 800, 1000, 2


def tasks() -> list[dict[str, Any]]:
    """Every oracle world, in a fixed order: the grid's n = 400, low-noise cells."""
    return [{"pool": pool, "L": L, "k": k, "i": i} for pool in POOLS for L in L_VALUES
            for k in dr.K_VALUES for i in range(dr.SEEDS)]  # fmt: skip


def key_of(t: dict[str, Any]) -> str:
    return f"{t['pool']}_L{t['L']}_k{t['k']}_{t['i']:02d}"


def grid_task(t: dict[str, Any]) -> dict[str, Any]:
    """The grid task whose world the oracle reads (its seed comes from the cell, D-078)."""
    return {"stage": "grid", "L": t["L"], "k": t["k"], "n": 400, "noise": "low", "p0": P0,
            "i": t["i"]}  # fmt: skip


def context(pool: str) -> dict[str, Any]:
    """Arm B's context, with the whole kraken catalogue as the pool if asked."""
    from gymlab.worlds.ligands import TEST_LIGANDS

    c = dr.context()
    if pool == "catalogue":
        cat = c["cat"]
        skip = set(cat.original.values()) | set(TEST_LIGANDS)
        c["pool"] = sorted(e for e in cat.z.index if e not in skip)
    elif pool != "domain":
        raise ValueError(f"unknown pool {pool!r}")
    return c


def ligand_effects(w: dict[str, Any], c: dict[str, Any]) -> dict[str, Any]:
    """Each fitted ligand's exact mean of ln k'_cat over its designs, centred: the full value and
    the descriptor part alone, with the ligands' descriptors (the encoder's own columns)."""
    from gymlab.worlds.dials import residual_part

    factor = c["cat"].factor
    L = len(w["cfg_l"].factors[factor].levels)
    e = w["enc_l"].encode(w["d_l"])
    p = dr.first_levels(w["params"], factor, L)
    cat = p.process_index("cat")
    desc = np.asarray(e.z) @ np.asarray(p.lfer.beta)[cat]
    full = desc + residual_part(p, e)[:, cat]
    lig = w["d_l"][factor].to_numpy()
    ents = list(w["entries"][:L])
    if any(int(np.sum(lig == g)) != dr.DESIGNS_PER_LIGAND for g in ents):
        raise ValueError("every ligand needs its full grid, so the other factors cancel")
    names = [r for r in w["enc_l"].descriptor_names if r.startswith(f"{factor}.")]
    cols = [w["enc_l"].descriptor_names.index(r) for r in names]
    first = np.array([int(np.flatnonzero(lig == g)[0]) for g in ents])
    x = np.asarray(e.z)[np.ix_(first, cols)]

    def centred(v: np.ndarray) -> np.ndarray:
        m = np.array([v[lig == g].mean() for g in ents])
        return np.asarray(m - m.mean(), dtype=float)

    return {"x": x, "full": centred(full), "slopes": centred(desc), "names": names}


def _model(x: Any, y: Any, robust: bool) -> None:
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    L, q = x.shape
    tau0 = P0 / max(q - P0, 1.0) / np.sqrt(L)  # as calibrate.model's horseshoe
    tau = numpyro.sample("tau", dist.HalfCauchy(tau0))
    lam = numpyro.sample("lam", dist.HalfCauchy(jnp.ones(q)))
    c2 = numpyro.sample("c2", dist.InverseGamma(2.0, 2.0))  # slab df 4, scale 1
    lam_t = jnp.sqrt(c2 * lam**2 / (c2 + tau**2 * lam**2))
    raw = numpyro.sample("raw", dist.Normal(jnp.zeros(q), 1.0))
    beta = numpyro.deterministic("beta", tau * lam_t * raw)
    a = numpyro.sample("a", dist.Normal(0.0, 2.0))
    s = numpyro.sample("s", dist.HalfNormal(CORRECTION_SD))
    mu = a + x @ beta
    like = dist.StudentT(STUDENT_NU, mu, s) if robust else dist.Normal(mu, s)
    numpyro.sample("y", like, obs=y)


def fit_slopes(x: np.ndarray, y: np.ndarray, robust: bool, seed: int) -> tuple[np.ndarray, int]:
    """Posterior draws of the slopes (draws x q) and the number of divergences."""
    import jax
    from numpyro.infer import MCMC, NUTS

    jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]
    m = MCMC(NUTS(_model, target_accept_prob=0.95), num_warmup=WARMUP, num_samples=SAMPLES,
             num_chains=CHAINS, chain_method="sequential", progress_bar=False)  # fmt: skip
    m.run(jax.random.PRNGKey(seed), x, y, robust, extra_fields=("diverging",))
    return np.asarray(m.get_samples()["beta"]), int(np.sum(m.get_extra_fields()["diverging"]))


def select(draws: np.ndarray, names: list[str]) -> dict[str, float]:
    """``select.selected_descriptors``'s rule on oracle draws: 80% interval excluding zero, at
    most four, by absolute median."""
    from gymlab.calibrate.select import SELECTED_LEVEL, SELECTED_MAX

    tail = (1.0 - SELECTED_LEVEL) / 2.0
    lo, hi = np.quantile(draws, [tail, 1.0 - tail], axis=0)
    med = np.median(draws, axis=0)
    ok = [j for j in range(draws.shape[1]) if lo[j] > 0.0 or hi[j] < 0.0]
    ok = sorted(ok, key=lambda j: -abs(med[j]))[:SELECTED_MAX]
    return {names[j]: float(med[j]) for j in ok}


def sign_recall(selected: dict[str, float], truth: dict[str, float]) -> float:
    return float(np.mean([a in selected and np.sign(selected[a]) == np.sign(b)
                          for a, b in truth.items()]))  # fmt: skip


def run_one(t: dict[str, Any]) -> dict[str, Any]:
    c = context(t["pool"])
    w = dr.world_and_data(grid_task(t), c)
    eff = ligand_effects(w, c)
    out: dict[str, Any] = {**t, "key": key_of(t), "world_seed": w["ws"], "active": w["active"],
                           "truth": w["truth"], "sd_slopes": float(np.std(eff["slopes"])),
                           "sd_full": float(np.std(eff["full"]))}  # fmt: skip
    for target, robust in (("full", True), ("slopes", False)):
        draws, div = fit_slopes(eff["x"], eff[target], robust, w["ws"])
        sel = select(draws, eff["names"])
        out[target] = {"selected": sel, "sign_recall": sign_recall(sel, w["truth"]),
                       "divergences": div}  # fmt: skip
    return out


def _worker(t: dict[str, Any]) -> str:
    return json.dumps(run_one(t))


def records() -> list[dict[str, Any]]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("*.json"))]


def run(workers: int, limit: int | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks() if not (OUT / f"{key_of(t)}.json").exists()][:limit]
    print(f"{len(todo)} oracle worlds to run", flush=True)
    for task, line, error in run_tasks(_worker, todo, workers):
        name = key_of(task)
        if error is not None:
            (OUT / f"{name}.error.txt").write_text(error, encoding="utf-8")
            print(f"{name}: ERROR {short_error(error)}", flush=True)
            continue
        (OUT / f"{name}.json").write_text(line, encoding="utf-8")
        (OUT / f"{name}.error.txt").unlink(missing_ok=True)
        rec = json.loads(line)
        print(f"{name}: full {rec['full']['sign_recall']:.2f}, slopes only "
              f"{rec['slopes']['sign_recall']:.2f}", flush=True)  # fmt: skip


def report() -> str:
    recs = records()
    lines = ["# Arm B's oracle: descriptor recovery with infinitely many points (D-095)", "",
             "Generated by `uv run python -m gymlab.audit.arm_b_oracle report`; do not edit by "
             "hand. Each world's exact per-ligand mean of ln k'_cat regressed on its ligands' 20 "
             "descriptors by the horseshoe at p0 = 1, with D-078's selection rule (module "
             "docstring). Cells: mean sign recall over ten worlds, the full target / the planted "
             "slopes alone. At k = 8 the rule's cap of four bounds sign recall by 0.5. "
             f"Divergences: worlds above 1% of the {SAMPLES * CHAINS} draws, the full target / "
             "the slopes alone (the latter's noise scale collapses towards zero, a funnel; its "
             "recovery is not weakened by it).", "",
             "| ligands | L | " + " | ".join(f"k = {k}" for k in dr.K_VALUES)
             + " | sd of the slope part / of the full effect (median) | worlds diverging |",
             "| --- | --- |" + " --- |" * (len(dr.K_VALUES) + 2)]  # fmt: skip
    for pool in POOLS:
        for L in L_VALUES:
            at = [r for r in recs if r["pool"] == pool and r["L"] == L]
            if not at:
                continue
            cells = []
            for k in dr.K_VALUES:
                rs = [r for r in at if r["k"] == k]
                cells.append(f"{np.mean([r['full']['sign_recall'] for r in rs]):.2f} / "
                             f"{np.mean([r['slopes']['sign_recall'] for r in rs]):.2f} "
                             f"({len(rs)})" if rs else "—")  # fmt: skip
            sd = (f"{np.median([r['sd_slopes'] for r in at]):.2f} / "
                  f"{np.median([r['sd_full'] for r in at]):.2f}")  # fmt: skip
            cap = SAMPLES * CHAINS / 100

            def diverging(target: str, rs: list[dict[str, Any]] = at, cap: float = cap) -> int:
                return sum(1 for r in rs if r[target]["divergences"] > cap)

            div = f"{diverging('full')}/{len(at)} / {diverging('slopes')}/{len(at)}"
            lines.append(f"| {pool} | {L} | " + " | ".join(cells) + f" | {sd} | {div} |")
    lines.append("")
    text = "\n".join(lines)
    REPORT.write_text(text, encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.audit.arm_b_oracle")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--limit", type=int, default=None)
    sub.add_parser("report")
    args = parser.parse_args(argv)
    if args.cmd == "run":
        run(args.workers, args.limit)
    else:
        report()
        print(f"wrote {REPORT.relative_to(dr.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
