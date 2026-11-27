"""The Phase 1 validation protocol for the catalysis world (EXECUTION_PLAN.md, Sections 6.6–7).

    uv run python -m gymlab.validate.protocol run --version 1 --workers 6
    uv run python -m gymlab.validate.protocol report --version 1

For every one of the 100 calibration subsamples (``validate.subsample``):

1. the DataGuard holds the subsample as the calibration tier and every other grid point as the
   validation tier; fitting code can reach calibration rows only;
2. the structure is selected on the calibration rows (``calibrate.select``, Section 6.5);
3. the selected model's posterior (400 draws, thinned, seeded) predicts the full grid;
   measurement draws with each draw's noise and the detection limit give the predictive
   interval and P(reported zero) on the validation rows;
4. metrics M1–M7 are computed (``validate.metrics``), and M8's two GPs are fitted to the same
   subsample and scored on M1, M2, M3, M5 and M6;
5. the identifiability summary (Section 6.7) and the mechanistic share (Section 6.3) are
   recorded.

One JSON record per subsample goes to data/processed/validation/v<version>/ (resumable), and
the thinned posterior draws to the same folder (``.npz``), for M9's sampled worlds. A fit that
fails the diagnostics is recorded and excluded from the metrics (reported, not used).

Validation outcomes are read only after the model version is frozen, and only to score
(``Tier`` access is through ``ValidationData``, never through a fitting call).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from gymlab.parallel import run_tasks, short_error

os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "processed" / "validation"
CONFIG = "shields_direct_arylation"
POSTERIOR_DRAWS = 400


def factor_lists(config: str = CONFIG) -> tuple[list[str], list[str], list[str]]:
    """Design columns, components and conditions, in the configuration's order (D-056)."""
    from gymlab.config import load_config

    cfg = load_config(ROOT / "configs" / "chemistry" / f"{config}.yaml")
    comps = [n for n, f in cfg.factors.items() if f.role == "component"]
    conds = [n for n, f in cfg.factors.items() if f.role in ("amount", "condition")]
    return comps + conds, comps, conds


# Shields' lists for the Shields-only steps (M9, M10, P1.8-P1.10), read from its configuration;
# the protocol itself takes its factor names from each configuration (P1.11).
DESIGN, COMPONENTS, CONDITIONS = factor_lists()


def results_folder(config: str, version: int) -> Path:
    """Shields keeps data/processed/validation/v<n>; other configurations get their own."""
    if config == CONFIG:
        return OUT / f"v{version}"
    return OUT.parent / f"validation_{config}" / f"v{version}"


def _context(config: str = CONFIG) -> dict[str, Any]:
    from gymlab.calibrate.model import model_spec
    from gymlab.calibrate.priors import load_priors
    from gymlab.config import load_config
    from gymlab.data.grids import load_grid
    from gymlab.descriptors.lookup import level_descriptors
    from gymlab.validate.subsample import features
    from gymlab.worlds.design import DesignEncoder

    cfg = load_config(ROOT / "configs" / "chemistry" / f"{config}.yaml")
    priors = load_priors(cfg.chemistry)
    components = [n for n, f in cfg.factors.items() if f.role == "component"]
    conditions = [n for n, f in cfg.factors.items() if f.role in ("amount", "condition")]
    design = components + conditions
    # catalogue descriptors only: a real grid never gets synthetic descriptors
    tables = level_descriptors(cfg) if cfg.descriptor_refs() else {}
    enc = DesignEncoder(cfg, tables)
    grid = load_grid(cfg)
    e_all = enc.encode(grid[design])
    return {
        "cfg": cfg, "priors": priors, "enc": enc, "grid": grid, "e_all": e_all,
        "spec": model_spec(cfg, enc, priors), "levels": tables, "design": design,
        "components": components, "conditions": conditions,
        "x_fill": features(grid[design], e_all, components, conditions),
    }  # fmt: skip


def _subset(e: Any, rows: list[int]) -> Any:
    from dataclasses import replace

    idx = np.asarray(rows)
    return replace(
        e, z=e.z[idx], level_index=e.level_index[idx], concentration=e.concentration[idx],
        temperature=e.temperature[idx],
        time_h=None if e.time_h is None else e.time_h[idx],
        loading_pct=None if e.loading_pct is None else e.loading_pct[idx],
    )  # fmt: skip


def posterior_draws(idata: Any, n: int, seed: int) -> list[dict[str, np.ndarray]]:
    post = idata.posterior
    total = post.sizes["chain"] * post.sizes["draw"]
    pick = np.sort(np.random.default_rng(seed).choice(total, size=min(n, total), replace=False))
    flat = {k: post[k].values.reshape(total, *post[k].shape[2:]) for k in post.data_vars
            if k not in ("mu", "loglik") and not k.startswith("part_")}  # fmt: skip
    return [{k: v[i] for k, v in flat.items()} for i in pick]


def predict(spec: Any, priors: Any, e_cal: Any, y_cal: np.ndarray, idata: Any,
            draws: list[dict[str, np.ndarray]], e_all: Any, val: np.ndarray, lod: float,
            seed: int) -> tuple[Any, np.ndarray]:  # fmt: skip
    """Posterior predictions over the full grid from the calibration model itself (its
    ``mu_pool`` at each kept draw, compiled to JAX); μ draws (S, N) are returned as well."""
    import arviz as az
    import pymc as pm

    from gymlab.calibrate.model import build_model
    from gymlab.validate.metrics import Predictions, reported_quantiles

    free = [k for k in draws[0] if k in idata.posterior.data_vars]
    thinned = az.from_dict(posterior={k: np.stack([d[k] for d in draws])[None] for k in free})
    with build_model(spec, priors, e_cal, y=y_cal, pool=e_all):
        pp = pm.sample_posterior_predictive(
            thinned,
            var_names=["mu_pool"],
            progressbar=False,
            compile_kwargs={"mode": "JAX"},
            random_seed=seed,
        )
    mu = np.asarray(pp.posterior_predictive["mu_pool"].values[0])
    rng = np.random.default_rng(seed)
    from gymlab.calibrate.noise import names as noise_names
    from gymlab.calibrate.noise import sd as noise_sd

    first, second = noise_names(spec.noise_form)
    sa = np.array([float(d[first]) for d in draws])[:, None]
    sr = np.array([float(d[second]) for d in draws])[:, None]
    mv = mu[:, val]
    meas = mv + rng.normal(size=mv.shape) * noise_sd(mv, sa, sr, spec.noise_form, spec.y_high)
    q05, q95, p0 = reported_quantiles(meas, lod)
    return Predictions(mean=mu.mean(axis=0), q05=q05, q95=q95, p_zero=p0), mu


def identifiability(spec: Any, priors: Any, enc_cal: Any, idata: Any, seed: int) -> dict[str, Any]:
    """Section 6.7: contraction per scalar parameter, |correlation| > 0.9 pairs, prior-driven."""
    import pymc as pm

    from gymlab.calibrate.model import build_model
    from gymlab.calibrate.sbc import scalar_parameters

    with build_model(spec, priors, enc_cal):
        prior = pm.sample_prior_predictive(draws=2000, random_seed=seed).prior
    pdraw = {k: prior[k].values[0] for k in prior.data_vars}
    post = idata.posterior
    qdraw = {k: post[k].values.reshape(-1, *post[k].shape[2:]) for k in post.data_vars}
    ps, qs = scalar_parameters(pdraw, spec), scalar_parameters(qdraw, spec)
    for k in ("gamma",):  # structure parameters with vector shape
        if k in qdraw:
            for j in range(np.asarray(qdraw[k]).shape[-1]):
                ps[f"{k}[{j}]"], qs[f"{k}[{j}]"] = pdraw[k][..., j], qdraw[k][..., j]
    for k in ("ln_kappa", "alpha_off"):
        if k in qdraw:
            ps[k], qs[k] = pdraw[k], qdraw[k]
    contraction = {k: float(1.0 - np.var(qs[k]) / np.var(ps[k])) for k in qs if np.var(ps[k]) > 0}
    names = sorted(contraction)
    m = np.column_stack([qs[k] for k in names])
    corr = np.corrcoef(m, rowvar=False)
    pairs = [(names[i], names[j], float(corr[i, j])) for i in range(len(names))
             for j in range(i + 1, len(names)) if abs(corr[i, j]) > 0.9]  # fmt: skip
    return {"contraction": contraction, "high_correlation": pairs,
            "prior_driven": [k for k in names if contraction[k] < 0.2]}  # fmt: skip


def mechanistic_share(spec: Any, draws: list[dict[str, np.ndarray]], e_all: Any) -> float:
    """Share of the variance of ln k′_cat over the grid explained by descriptor terms (Section
    6.3), at the posterior mean of the descriptor part and of the random effects."""
    from gymlab.calibrate.model import world_params

    desc, resid = [], []
    cat = spec.pidx("cat")
    for d in draws[:100]:
        wp = world_params(spec, d)
        lin = e_all.z @ np.asarray(wp.lfer.beta)[cat]
        if len(wp.pairs):
            prod = e_all.z[:, wp.pairs[:, 0]] * e_all.z[:, wp.pairs[:, 1]]
            lin = lin + prod @ np.asarray(wp.lfer.gamma)[cat]
        u = np.zeros(len(lin))
        for f, eff in wp.level_effects.items():
            u += eff[e_all.level_index[:, e_all.component_names.index(f)], cat]
        for (a, b), eff in wp.pair_effects.items():
            ia = e_all.level_index[:, e_all.component_names.index(a)]
            ib = e_all.level_index[:, e_all.component_names.index(b)]
            u += eff[ia, ib, cat]
        desc.append(lin)
        resid.append(u)
    dm, um = np.mean(desc, axis=0), np.mean(resid, axis=0)
    return float(np.var(dm) / np.var(dm + um))


def run_one(key: str, rows: tuple[int, ...], version: int, seed: int,
            config: str = CONFIG) -> dict[str, Any]:  # fmt: skip
    from gymlab.baselines.gp import fit_predict, gp_features
    from gymlab.calibrate.guard import DataGuard
    from gymlab.calibrate.select import select
    from gymlab.validate.metrics import subsample_metrics

    c = _context(config)
    grid, e_all, spec, priors = c["grid"], c["e_all"], c["spec"], c["priors"]
    comps, conds = c["components"], c["conditions"]
    n = len(grid)
    cal = sorted(rows)
    val_rows = sorted(set(range(n)) - set(cal))
    guard = DataGuard.build(f"{config}_v{version}_{key}", calibration=cal, validation=val_rows)
    y_all = grid["yield"].to_numpy(dtype=float)
    e_cal = _subset(e_all, cal)
    start = time.perf_counter()
    sel = select(c["cfg"], spec, priors, guard, cal, e_cal, y_all[cal], seed=seed)
    rec: dict[str, Any] = {
        "key": key, "version": version, "n_cal": len(cal), "rows": cal,
        "selection": sel.summary(), "method": sel.method,
        "diagnostics": sel.diagnostics.__dict__, "accepted": sel.diagnostics.accepted,
        "fit_seconds": time.perf_counter() - start,
    }  # fmt: skip
    val = np.zeros(n, dtype=bool)
    val[val_rows] = True
    lod = spec.lod
    if sel.diagnostics.accepted:
        draws = posterior_draws(sel.idata, POSTERIOR_DRAWS, seed + 1)
        pred, _ = predict(sel.spec, priors, e_cal, y_all[cal], sel.idata, draws, e_all, val,
                          lod, seed + 2)  # fmt: skip
        rec["grey"] = subsample_metrics(grid, y_all, val, pred, lod, comps, c["levels"])
        rec["identifiability"] = identifiability(sel.spec, priors, e_cal, sel.idata, seed + 3)
        rec["mechanistic_share"] = mechanistic_share(sel.spec, draws, e_all)
        folder = results_folder(config, version)
        arrays = {k: np.stack([d[k] for d in draws]) for k in draws[0]}
        np.savez_compressed(folder / f"{key}_posterior.npz", **arrays)  # type: ignore[arg-type]
    for feat in gp_features(grid, e_all.z, comps, conds):
        gp = fit_predict(feat.x[cal], y_all[cal], feat.x, val, lod, seed + 4)
        rec[f"gp_{feat.name}"] = subsample_metrics(grid, y_all, val, gp, lod, comps, c["levels"])
    return rec


def _worker(args: tuple[str, tuple[int, ...], int, int, str]) -> str:
    return json.dumps(run_one(*args), default=float)


def check_version(config: str, version: int) -> None:
    """A validation version is the configuration's model version: refuse a mismatch, so a run
    never scores one model under another's name (D-052). Earlier versions are rerun from their
    frozen commit (docs/validation_log.md)."""
    from gymlab.config import load_config

    current = load_config(ROOT / "configs" / "chemistry" / f"{config}.yaml").version
    if version != current:
        raise SystemExit(f"{config} is model version {current}; check out the commit of version "
                         f"{version} (docs/validation_log.md) to rerun it")  # fmt: skip


def tasks(subs: list[Any], folder: Path, version: int, seed: int, only: str | None,
          config: str) -> tuple[list[Any], list[tuple[Any, ...]]]:  # fmt: skip
    """The subsamples chosen by ``only`` and those of them still to run. A subsample's seed is
    its place in the whole plan, so a run limited by ``--only`` gives it the same seed as a
    full run, and two sizes never share a seed (D-060)."""
    chosen = [(i, s) for i, s in enumerate(subs) if not only or s.key.startswith(only)]
    todo = [(s.key, s.rows, version, seed + i, config) for i, s in chosen
            if not (folder / f"{s.key}.json").exists()]  # fmt: skip
    return [s for _, s in chosen], todo


def run(version: int, workers: int, seed: int, only: str | None = None,
        config: str = CONFIG) -> None:  # fmt: skip
    from gymlab.validate.subsample import LEARNING_CURVE_V3, PLAN, plan

    check_version(config, version)

    folder = results_folder(config, version)
    folder.mkdir(parents=True, exist_ok=True)
    c = _context(config)
    # version 3 adds Arm A's learning curve to 800 points (D-075), after the 100 earlier ones
    sizes = PLAN + LEARNING_CURVE_V3 if version >= 3 else PLAN
    subs = plan(len(c["grid"]), c["x_fill"], sizes=sizes)
    chosen, todo = tasks(subs, folder, version, seed, only, config)
    print(f"{len(chosen) - len(todo)} done, {len(todo)} to run with {workers} workers", flush=True)
    for task, line, error in run_tasks(_worker, todo, workers):
        key = task[0]
        err_file = folder / f"{key}.error.txt"
        if error is not None:  # kept visible: the report lists it; a rerun retries it (D-059)
            err_file.write_text(error, encoding="utf-8")
            print(f"{key}: ERROR {short_error(error)}\n{error}", flush=True)
            continue
        rec = json.loads(line)
        (folder / f"{key}.json").write_text(line, encoding="utf-8")
        err_file.unlink(missing_ok=True)
        print(f"{key}: {rec['selection']['structure']}, accepted={rec['accepted']}, "
              f"{rec['fit_seconds']:.0f} s", flush=True)  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.validate.protocol")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--version", type=int, required=True)
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--seed", type=int, default=20261125)
    r.add_argument("--only", default=None, help="run only subsample keys with this prefix")
    r.add_argument("--config", default=CONFIG)
    rep = sub.add_parser("report")
    rep.add_argument("--version", type=int, required=True)
    rep.add_argument("--config", default=CONFIG)
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.version, args.workers, args.seed, args.only, args.config)
    else:
        from gymlab.validate.report import write_report

        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        name = "phase1_validation" if args.config == CONFIG else f"phase1_validation_{args.config}"
        if args.version > 1:  # each version keeps its own report (D-057)
            name = f"{name}_v{args.version}"
        print(write_report(results_folder(args.config, args.version), args.version, name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
