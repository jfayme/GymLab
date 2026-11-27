"""Validation protocol for the formulation world (EXECUTION_PLAN.md, Sections 6.6, 7, 8.3; P2.3).

    uv run python -m gymlab.validate.formulation_protocol run --version 1 --workers 6
    uv run python -m gymlab.validate.formulation_protocol report --version 1

As Phase 1, with the Section 8.3 adaptations:

- tiers: the BB test rows (fixed 10%, data/splits/hypbo_bb_test.json) are never read; the
  other 607 BB rows are the pool, each subsample's calibration rows come from it and the rest
  is the validation tier. SC is not fitted here (a separate batch, reported separately);
- 100 subsamples, as Section 6.6 (n_cal 50: 30 random and 30 space-filling; 25 and 100: 10 of
  each). Space-filling is greedy maximin over the amounts scaled to the design range;
- structure: the pairwise operator is ``infer``: pairwise terms are kept only if PSIS-LOO
  supports them by Δelpd ≥ 4 and ≥ 2 SE. The model has no per-observation random effects; the
  share of points with Pareto k > 0.7 is recorded per subsample and the report flags any above
  10% (the 10-fold fallback is not yet implemented for this world);
- metrics: M1, M2 (top 5% of the measured pool), M3 (measured percentile of the validation
  point with the highest prediction), M4, M5 and M8 (a Matérn 5/2 ARD GP on the same scaled
  amounts). M6 is not used: BB has 0.5% zeros, below the 5% the plan requires.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "processed" / "validation_formulation"
DRAWS = 400


def pool_frame() -> Any:
    from gymlab.data.hypbo import build

    bb, _ = build()
    return bb[bb["tier"] == "pool"].reset_index(drop=True)  # test rows never leave build()


def _fit(
    d: Any, y: np.ndarray, pairwise: bool, guard: Any, rows: list[int], seed: int
) -> tuple[Any, Any]:
    import pymc as pm

    from gymlab.calibrate.fit import diagnose, free_variables
    from gymlab.calibrate.formulation_model import build_model

    guard.check_fit_rows(rows)
    model = build_model(d, y=y, pairwise=pairwise, pointwise=True)
    with model:
        idata = pm.sample(
            draws=1000,
            tune=1000,
            chains=4,
            target_accept=0.95,
            random_seed=seed,
            nuts_sampler="numpyro",
            progressbar=False,
            compute_convergence_checks=False,
        )
    idata.add_groups(log_likelihood=idata.posterior[["loglik"]].rename({"loglik": "y"}))
    return idata, diagnose(idata, free_variables(model))


def _subset(d: Any, rows: list[int]) -> Any:
    from gymlab.calibrate.formulation_model import FormulationData

    idx = np.asarray(rows)
    return FormulationData({k: v[idx] for k, v in d.conc.items()}, d.z[idx], d.is_sc[idx])


def predict(idata: Any, d_all: Any, pairwise: bool, lod: float, val: np.ndarray, seed: int) -> Any:
    import jax
    import jax.numpy as jnp

    from gymlab.calibrate.formulation_model import T6Spec, mean_h2
    from gymlab.validate.metrics import Predictions, reported_quantiles

    spec = T6Spec.load()

    post = idata.posterior
    total = post.sizes["chain"] * post.sizes["draw"]
    pick = np.sort(np.random.default_rng(seed).choice(total, DRAWS, replace=False))

    def flat(k: str) -> np.ndarray:
        return np.asarray(np.asarray(post[k].values.reshape(total, *post[k].shape[2:]))[pick])

    mus = []
    for i in range(DRAWS):
        v = {k: flat(k)[i] for k in ("H_base", "omega", "K_Q", spec.roles["absorber"]["parameter"])}
        for role in spec.roles["acid_systems"].values():  # pKa vectors (D-056)
            v[role["parameter"]] = list(flat(role["parameter"])[i])
        if pairwise:
            v["theta"] = jnp.asarray(flat("theta")[i])
        mus.append(np.asarray(mean_h2(d_all, v, jnp, jax.lax.stop_gradient, pairwise)))
    mu = np.stack(mus)
    rng = np.random.default_rng(seed + 1)
    sa, sr = flat("sigma_abs")[:, None], flat("sigma_rel")[:, None]
    meas = mu[:, val] + rng.normal(size=mu[:, val].shape) * (sa + sr * mu[:, val])
    q05, q95, p0 = reported_quantiles(meas, lod)
    q95 = np.quantile(np.where(meas < lod, 0.0, meas), 0.95, axis=0)  # no upper censoring for H2
    return Predictions(mean=mu.mean(axis=0), q05=q05, q95=q95, p_zero=p0)


def metrics(y: np.ndarray, val: np.ndarray, pred: Any) -> dict[str, Any]:
    from scipy import stats

    from gymlab.validate.metrics import top_set

    yv, mv = y[val], pred.mean[val]
    top = top_set(y)  # measured top 5% of the pool, with ties
    t_hat = np.argsort(-pred.mean, kind="stable")[: len(top)]
    vi = np.flatnonzero(val)
    best_val = int(vi[np.argmax(pred.mean[val])])
    return {
        "M1_spearman": float(stats.spearmanr(mv, yv).statistic),
        "M1_kendall_tau_b": float(stats.kendalltau(mv, yv, variant="b").statistic),
        "M2_top5_recall": len(set(top.tolist()) & set(t_hat.tolist())) / len(top),
        "M3_best_percentile": float(stats.percentileofscore(yv, y[best_val], kind="weak")),
        "M3_best_in_top5": bool(best_val in set(top.tolist())),
        "M4_mae": float(np.mean(np.abs(mv - yv))),
        "M5_coverage90": float(np.mean((yv >= pred.q05) & (yv <= pred.q95))),
    }


def run_one(key: str, rows: tuple[int, ...], version: int, seed: int) -> dict[str, Any]:
    from gymlab.baselines.gp import fit_predict
    from gymlab.calibrate.formulation_model import Standardiser
    from gymlab.calibrate.guard import DataGuard
    from gymlab.calibrate.select import compare, loo_score

    pool = pool_frame()
    y = pool["h2_umol"].to_numpy(dtype=float)
    d_all = Standardiser.from_bounds().encode(pool)
    cal = sorted(rows)
    n = len(pool)
    val_rows = sorted(set(range(n)) - set(cal))
    guard = DataGuard.build(f"her_bb_v{version}_{key}", calibration=cal, validation=val_rows)
    d_cal = _subset(d_all, cal)
    start = time.perf_counter()
    fits = {}
    for k, pw in enumerate((False, True)):
        idata, diag = _fit(d_cal, y[cal], pw, guard, cal, seed + 10 * k)
        fits[pw] = (idata, diag, loo_score(idata, "pairwise" if pw else "base", diag))
    cmp = compare(fits[False][2], fits[True][2], "pairwise")
    bad = max(fits[False][2].pareto_bad_share, fits[True][2].pareto_bad_share)
    pairwise = bool(cmp.kept and fits[True][1].accepted)
    idata, diag, _ = fits[pairwise]
    rec: dict[str, Any] = {
        "key": key,
        "version": version,
        "n_cal": len(cal),
        "rows": cal,
        "pairwise": pairwise,
        "comparison": cmp.__dict__,
        "pareto_bad_share": bad,
        "accepted": diag.accepted,
        "diagnostics": diag.__dict__,
        "fit_seconds": time.perf_counter() - start,
    }
    val = np.zeros(n, dtype=bool)
    val[val_rows] = True
    lod = 0.1
    if diag.accepted:
        rec["grey"] = metrics(y, val, predict(idata, d_all, pairwise, lod, val, seed + 2))
    gp = fit_predict(d_all.z[cal], y[cal], d_all.z, val, lod, seed + 3)
    rec["gp"] = metrics(y, val, gp)
    return rec


def _worker(args: tuple[str, tuple[int, ...], int, int]) -> str:
    return json.dumps(run_one(*args), default=float)


def run(version: int, workers: int, seed: int) -> None:
    from gymlab.calibrate.formulation_model import Standardiser
    from gymlab.validate.subsample import plan

    folder = OUT / f"v{version}"
    folder.mkdir(parents=True, exist_ok=True)
    pool = pool_frame()
    x = Standardiser.from_bounds().encode(pool).z
    subs = plan(len(pool), x, seed=seed)
    todo = [
        (s.key, s.rows, version, seed + i)
        for i, s in enumerate(subs)
        if not (folder / f"{s.key}.json").exists()
    ]
    print(f"{len(subs) - len(todo)} done, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=1) as ex:
        for line in ex.map(_worker, todo):
            rec = json.loads(line)
            (folder / f"{rec['key']}.json").write_text(line, encoding="utf-8")
            print(
                f"{rec['key']}: pairwise={rec['pairwise']}, accepted={rec['accepted']}", flush=True
            )


def report(version: int) -> str:
    from gymlab.validate.metrics import summarise

    recs = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((OUT / f"v{version}").glob("n*.json"))
    ]
    main = [r for r in recs if r["n_cal"] == 50]
    keys = ["M1_spearman", "M2_top5_recall", "M3_best_percentile", "M4_mae", "M5_coverage90"]

    def ev(model: str, rs: list[dict[str, Any]]) -> dict[str, Any]:
        used = [r for r in rs if model in r]
        out: dict[str, Any] = {k: summarise([r[model][k] for r in used]) for k in keys}
        out["M3_share_top5"] = (
            float(np.mean([r[model]["M3_best_in_top5"] for r in used])) if used else float("nan")
        )
        out["n"] = len(used)
        return out

    g, gp = ev("grey", main), ev("gp", main)
    ok = {
        "M1": g["M1_spearman"]["median"] >= 0.6,
        "M2": g["M2_top5_recall"]["median"] >= 0.4,
        "M3": g["M3_share_top5"] >= 0.7,
        "M5": 0.80 <= g["M5_coverage90"]["median"] <= 0.95,
    }
    better = {
        "M1": g["M1_spearman"]["median"] > gp["M1_spearman"]["median"],
        "M2": g["M2_top5_recall"]["median"] > gp["M2_top5_recall"]["median"],
        "M3": g["M3_share_top5"] > gp["M3_share_top5"],
        "M5": abs(g["M5_coverage90"]["median"] - 0.9) < abs(gp["M5_coverage90"]["median"] - 0.9),
    }
    lines = [
        f"# Phase 2 validation: formulation world, model version {version} (P2.3)",
        "",
        "Generated by `uv run python -m gymlab.validate.formulation_protocol report`; do not "
        "edit by hand. BB pool (607 rows; the fixed 10% test tier unread), 100 subsamples. "
        "M6 not used (0.5% zeros in BB).",
        "",
        f"- Fits accepted: {sum(r['accepted'] for r in recs)}/{len(recs)}; pairwise terms "
        f"kept in {sum(r['pairwise'] for r in recs)}.",
        "",
        "| Metric (n_cal = 50) | Grey box | GP | Pass level | Pass |",
        "| --- | --- | --- | --- | --- |",
    ]
    for k, lvl, m in (
        ("M1_spearman", "≥ 0.6", "M1"),
        ("M2_top5_recall", "≥ 0.4", "M2"),
        ("M3_best_percentile", "report", None),
        ("M4_mae", "report", None),
        ("M5_coverage90", "0.80–0.95", "M5"),
    ):
        lines.append(
            f"| {k} | {g[k]['median']:.2f} ({g[k]['q10']:.2f}–{g[k]['q90']:.2f}) | "
            f"{gp[k]['median']:.2f} | {lvl} | "
            f"{'—' if m is None else ('yes' if ok[m] else '**no**')} |"
        )
    lines.append(
        f"| M3 best in measured top 5% | {g['M3_share_top5']:.0%} | "
        f"{gp['M3_share_top5']:.0%} | ≥ 70% | {'yes' if ok['M3'] else '**no**'} |"
    )
    flagged = [r["key"] for r in recs if r.get("pareto_bad_share", 0.0) > 0.1]
    lines += [
        "",
        f"- Subsamples with more than 10% of Pareto k > 0.7 (LOO unreliable): "
        f"{len(flagged)}" + (f" ({', '.join(flagged)})" if flagged else "") + ".",
    ]
    lines += [
        "",
        f"- M8 (grey box better than the GP on ≥ 3 of M1, M2, M3, M5): "
        f"{sum(better.values())} of 4 ({', '.join(k for k, v in better.items() if v)}).",
        "",
    ]
    text = "\n".join(lines)
    (ROOT / "reports" / "phase2_validation.md").write_text(text, encoding="utf-8")
    return text


def smoke(seed: int) -> dict[str, Any]:
    """Fit the first n_cal = 50 calibration subsample with and without pairwise terms and report
    the fit diagnostics and times only (D-058). Validation rows are never scored: this checks
    that the configuration-driven T6 model (D-056) samples, and times the full run's unit."""
    from gymlab.calibrate.formulation_model import Standardiser
    from gymlab.calibrate.guard import DataGuard
    from gymlab.calibrate.select import loo_score
    from gymlab.validate.subsample import plan

    pool = pool_frame()
    y = pool["h2_umol"].to_numpy(dtype=float)
    d_all = Standardiser.from_bounds().encode(pool)
    sub = plan(len(pool), d_all.z, seed=seed)[0]
    cal = sorted(sub.rows)
    guard = DataGuard.build(f"her_bb_smoke_{sub.key}", calibration=cal,
                            validation=sorted(set(range(len(pool))) - set(cal)))  # fmt: skip
    d_cal = _subset(d_all, cal)
    out: dict[str, Any] = {"key": sub.key, "n_cal": len(cal), "fits": {}}
    for k, pw in enumerate((False, True)):
        start = time.perf_counter()
        idata, diag = _fit(d_cal, y[cal], pw, guard, cal, seed + 10 * k)
        sc = loo_score(idata, "pairwise" if pw else "base", diag)  # calibration rows only
        out["fits"]["pairwise" if pw else "base"] = {
            "accepted": diag.accepted, "diagnostics": diag.__dict__,
            "pareto_bad_share": sc.pareto_bad_share, "seconds": time.perf_counter() - start,
        }  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "smoke.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.validate.formulation_protocol")
    parser.add_argument("command", choices=("run", "report", "smoke"))
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    if args.command == "run":
        run(args.version, args.workers, args.seed)
    elif args.command == "smoke":
        print(json.dumps(smoke(args.seed), indent=1, default=float))
    else:
        print(report(args.version))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
