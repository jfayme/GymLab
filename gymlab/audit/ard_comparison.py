"""Arm B's ARD comparison: does a GP with automatic relevance determination find the active
ligand descriptors better than the horseshoe? (PI, D-081)

    uv run python -m gymlab.audit.ard_comparison run --workers 14
    uv run python -m gymlab.audit.ard_comparison report

Every Arm B world (``audit.data_requirements``: the p0 stage's, the grid's and the component
stage's) is rebuilt with the same seed, so the ARD GP sees exactly the calibration rows and
readings the horseshoe fit saw. A world does not depend on p0, so it gets one ARD fit.

**The model**: BoTorch's standard SingleTaskGP (one lengthscale per input with dimension-scaled
priors, inputs scaled to [0, 1] over the world's pool, outcome standardised), the model GP-EI
uses (D-073), fitted to the calibration readings over every descriptor plus ln concentration and
temperature. No outcome outside the calibration rows enters the fit.

**Selection, mirroring the horseshoe's rule** (``select.selected_descriptors``, D-078): for each
ligand descriptor, the average change in the GP's predicted yield when that input moves by 5% of
its range (a central difference) over 100 of the fitted ligands' designs, with its posterior mean
and sd under the fitted GP (a linear functional of the GP, so exact given the hyperparameters). A
descriptor is selected when the 80% interval of that effect excludes zero; at most four, by
absolute mean. Its sign is the sign of the mean effect.

**Measured**: precision, recall and sign recall as for the horseshoe; the ranking of the active
descriptors above the inactive ones (AUC), by inverse lengthscale and by |effect| / sd; and M1
and new-ligand ρ from the GP's posterior mean, as in Arm B. Records: one JSON file per world.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any

import numpy as np

import gymlab.audit.data_requirements as dr
from gymlab.parallel import run_tasks, short_error

os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")

OUT = dr.OUT / "ard"
REPORT = dr.ROOT / "reports" / "phase1_data_requirements_ard.md"
EFFECT_POINTS = 100
EFFECT_STEP = 0.05  # a share of each input's range over the pool
Z_80 = 1.2815515655446004  # the 90th percentile of the standard normal: an 80% interval
SELECTED_MAX = 4  # as the horseshoe's rule (D-078)
Cell = tuple[str, dict[str, Any]]


def world_key(t: dict[str, Any]) -> str:
    comp = f"_c{t['components']}" if t.get("components", 3) != 3 else ""
    return f"L{t['L']}{comp}_k{t['k']}_n{t['n']}_{t['noise']}_{t['i']:02d}"


def worlds() -> list[dict[str, Any]]:
    """Every Arm B world once (its p0 does not change it), in the stages' order."""
    out: dict[str, dict[str, Any]] = {}
    for stage in ("p0", "grid", "components"):
        for t in dr.tasks(stage, None if stage == "p0" else 1.0):
            out.setdefault(world_key(t), {**t, "source": stage})
    for t in dr.retired_grid_tasks(1.0):  # the grid's n = 25 worlds, retired (D-085); kept
        out.setdefault(world_key(t), {**t, "source": "grid"})
    return list(out.values())


def inputs(enc: Any, designs: Any) -> np.ndarray:
    """Descriptors, ln concentration and temperature of each design."""
    e = enc.encode(designs)
    return np.column_stack([e.z, np.log(np.asarray(e.concentration, dtype=float)),
                            np.asarray(e.temperature, dtype=float)])  # fmt: skip


def fit_gp(x: np.ndarray, y: np.ndarray, bounds: np.ndarray, seed: int) -> tuple[Any, bool]:
    """BoTorch's standard SingleTaskGP on the calibration readings; True if the fit failed
    (the initial hyperparameters then stay, as in GP-EI)."""
    import torch
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Normalize, Standardize
    from gpytorch.mlls import ExactMarginalLogLikelihood

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    tx = torch.as_tensor(x, dtype=torch.float64)
    ty = torch.as_tensor(y, dtype=torch.float64).unsqueeze(-1)
    tb = torch.as_tensor(bounds, dtype=torch.float64)
    gp = SingleTaskGP(tx, ty, input_transform=Normalize(d=x.shape[1], bounds=tb),
                      outcome_transform=Standardize(m=1))  # fmt: skip
    try:
        fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
        failed = False
    except Exception:  # counted in the record
        failed = True
    gp.eval()
    return gp, failed


def lengthscales(gp: Any) -> np.ndarray:
    k = gp.covar_module
    while hasattr(k, "base_kernel"):
        k = k.base_kernel
    return np.asarray(k.lengthscale.detach().numpy(), dtype=float).ravel()


def predict(gp: Any, x: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        out = gp.posterior(torch.as_tensor(x, dtype=torch.float64)).mean.squeeze(-1).numpy()
    return np.asarray(out, dtype=float)


def effect(gp: Any, x: np.ndarray, j: int, step: float) -> tuple[float, float]:
    """Mean and sd of the average change in the GP along input ``j`` when it moves by ``step``
    (centred on each row of ``x``): a linear functional of the GP posterior."""
    import torch

    xp, xm = x.copy(), x.copy()
    xp[:, j] += step / 2.0
    xm[:, j] -= step / 2.0
    with torch.no_grad():
        post = gp.posterior(torch.as_tensor(np.vstack([xp, xm]), dtype=torch.float64))
        mean = post.mean.squeeze(-1).numpy()
        cov = post.distribution.covariance_matrix.numpy()
    n = len(x)
    a = np.r_[np.full(n, 1.0 / n), np.full(n, -1.0 / n)]
    return float(a @ mean), float(np.sqrt(max(float(a @ cov @ a), 0.0)))


def select(eff: dict[str, tuple[float, float]]) -> list[str]:
    """The descriptors whose effect's 80% interval excludes zero; at most four, by |mean|."""
    clear = [r for r, (m, s) in eff.items() if abs(m) > Z_80 * s]
    return sorted(sorted(clear, key=lambda r: -abs(eff[r][0]))[:SELECTED_MAX])


def run_one(t: dict[str, Any]) -> dict[str, Any]:
    from scipy import stats

    start = time.perf_counter()
    c = dr.context()
    w = dr.world_and_data(t, c)
    factor, cal, d_l, y_l = c["cat"].factor, w["cal"], w["d_l"], w["y_l"]
    x_l, x_new = inputs(w["enc_all"], d_l), inputs(w["enc_all"], w["d_new"])
    names = [*w["enc_all"].descriptor_names, "ln_concentration", "temperature"]
    pool = np.vstack([x_l, x_new])
    lo, hi = pool.min(axis=0), pool.max(axis=0)
    hi = np.where(hi > lo, hi, lo + 1.0)  # a constant column is not scaled
    gp, failed = fit_gp(x_l[cal], y_l[cal], np.vstack([lo, hi]), w["ws"])
    ls = lengthscales(gp)
    rng = np.random.default_rng(np.random.SeedSequence([w["ws"], 0xA4D]))
    pts = x_l[rng.choice(len(x_l), size=min(EFFECT_POINTS, len(x_l)), replace=False)]
    lig = [j for j, r in enumerate(names) if r.startswith(f"{factor}.")]
    eff = {names[j]: effect(gp, pts, j, EFFECT_STEP * float(hi[j] - lo[j])) for j in lig}
    picked = select(eff)
    active, truth = w["active"], w["truth"]
    hits = set(picked) & set(active)
    mu_l, mu_n = predict(gp, x_l), predict(gp, x_new)
    val = np.setdiff1d(np.arange(len(d_l)), cal)
    ok_v, ok_n = np.isfinite(y_l[val]), np.isfinite(w["y_new"])
    return {
        **{k: t[k] for k in ("source", "L", "k", "n", "noise", "i")},
        "components": int(t.get("components", 3)), "key": world_key(t),
        "world_seed": w["ws"], "active": active, "truth": truth, "n_cal": len(cal),
        "fit_failed": failed, "selected": picked,
        "precision": len(hits) / len(picked) if picked else float("nan"),
        "recall": len(hits) / len(active),
        "sign_recall": float(np.mean([r in picked and np.sign(eff[r][0]) == np.sign(truth[r])
                                      for r in active])),
        "auc_lengthscale": dr.auc({names[j]: 1.0 / float(ls[j]) for j in lig}, active),
        "auc_effect": dr.auc({r: abs(m) / s if s > 0 else 0.0 for r, (m, s) in eff.items()},
                           active),
        "M1": float(stats.spearmanr(mu_l[val][ok_v], y_l[val][ok_v]).statistic),
        "new_ligand_rho": float(stats.spearmanr(mu_n[ok_n], w["y_new"][ok_n]).statistic),
        **dr.ligand_scores(mu_n, w["y_new"], w["d_new"][factor].to_numpy()),
        "lengthscales": {names[j]: float(ls[j]) for j in range(len(names))},
        "effects": {r: [m, s] for r, (m, s) in eff.items()},
        "seconds": time.perf_counter() - start,
    }  # fmt: skip


def _worker(t: dict[str, Any]) -> str:
    return json.dumps(run_one(t), default=float)


def records() -> list[dict[str, Any]]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("*.json"))]


def run(workers: int, source: str | None = None, limit: int | None = None,
        L: int | None = None) -> None:  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [t for t in dr.only_L(worlds(), L) if (source is None or t["source"] == source)
            and not (OUT / f"{world_key(t)}.json").exists()]  # fmt: skip
    if limit is not None:
        todo = todo[:limit]
    print(f"{len(todo)} ARD fits to run", flush=True)
    for task, line, error in run_tasks(_worker, todo, workers):
        name = world_key(task)
        if error is not None:
            (OUT / f"{name}.error.txt").write_text(error, encoding="utf-8")
            print(f"{name}: ERROR {short_error(error)}", flush=True)
            continue
        (OUT / f"{name}.json").write_text(line, encoding="utf-8")
        (OUT / f"{name}.error.txt").unlink(missing_ok=True)
        rec = json.loads(line)
        print(f"{name}: recall={rec['recall']:.2f} selected={rec['selected']} "
              f"({rec['seconds']:.0f} s)", flush=True)  # fmt: skip


def _mean(rs: list[dict[str, Any]], key: str) -> str:
    v = [r[key] for r in rs if key in r and np.isfinite(r[key])]
    return f"{np.mean(v):.2f}" if v else "—"


def compare(ard: list[dict[str, Any]], hs: list[dict[str, Any]], cells: list[Cell]) -> list[str]:
    """Table rows: for each cell (fields to match), the horseshoe's accepted fits against ARD's
    fits on the same worlds."""
    rows = []
    for label, match in cells:
        h = [r for r in hs if r["accepted"] and all(r.get(k, 3 if k == "components" else None)
                                                    == v for k, v in match.items())]  # fmt: skip
        a = [r for r in ard if all(r.get(k) == v for k, v in match.items())]
        pairs = [(_mean(h, key_h), _mean(a, key_a)) for key_h, key_a in
                 (("recall", "recall"), ("precision", "precision"),
                  ("sign_recall", "sign_recall"), ("auc", "auc_effect"),
                  ("new_ligand_rho", "new_ligand_rho"), ("ligand_rho", "ligand_rho"),
                  ("best_ligand_hit", "best_ligand_hit"), ("M1", "M1"))]  # fmt: skip
        cells_text = " | ".join(f"{x} / {y}" for x, y in pairs)
        rows.append(f"| {label} | {len(h)} / {len(a)} | {cells_text} "
                    f"| {_mean(a, 'auc_lengthscale')} |")  # fmt: skip
    return rows


def cells() -> list[Cell]:
    out: list[Cell] = [
        (f"p0 stage, L = 12, n = 50, k = {k}", {"L": 12, "n": 50, "k": k, "components": 3})
        for k in dr.K_VALUES
    ]
    sizes = sorted(dr.GRID["n"] + dr.GRID_RETIRED_N)
    out += [(f"grid, L = {L}, n = {n}" + (" (retired)" if n in dr.GRID_RETIRED_N else ""),
             {"L": L, "n": n, "components": 3})
            for L in dr.GRID["L"] for n in sizes
            if n in dr.GRID_RETIRED_N or dr.grid_allows(L, n)]  # fmt: skip
    out += [(f"{c} component(s), L = 12, n = {n}", {"components": c, "n": n})
            for c, n in dr.component_cells()]  # fmt: skip
    return out


def report() -> str:
    ard = records()
    p0 = dr.chosen_p0()
    hs = [r for r in dr.records("p0") if p0 is not None and float(r["p0"]) == p0]
    hs += dr.records("grid") + dr.records("components")
    lines = ["# Arm B: ARD against the horseshoe (PI, D-081)", "",
             "Generated by `uv run python -m gymlab.audit.ard_comparison report`; do not edit by "
             "hand. The same simulated worlds, calibration rows and readings for both; no real "
             "outcome was read. Each cell: horseshoe / ARD, means over the horseshoe's accepted "
             "fits and every ARD fit. AUC: the horseshoe by |posterior median| / 80% width where "
             "recorded, ARD by |effect| / sd; the last column ranks by ARD's inverse "
             "lengthscales.", "",
             "| cell | fits | recall | precision | sign recall | AUC | new-ligand ρ | ligand ρ "
             "| best ligand found | M1 | AUC, lengthscales |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]  # fmt: skip
    lines += compare(ard, hs, cells())
    failed = sum(r["fit_failed"] for r in ard)
    lines += ["", f"ARD fits: {len(ard)}; failed hyperparameter fits: {failed}.", ""]
    text = "\n".join(lines)
    REPORT.write_text(text, encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.audit.ard_comparison")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--source", choices=("p0", "grid", "components"), default=None)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--L", type=int, default=None, help="only the worlds with this many ligands")
    sub.add_parser("report")
    args = parser.parse_args(argv)
    if args.cmd == "run":
        run(args.workers, args.source, args.limit, args.L)
    else:
        report()
        print(f"wrote {REPORT.relative_to(dr.ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
