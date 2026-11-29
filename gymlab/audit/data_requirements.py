"""The data-requirements study, Arm B: simulated worlds with known truth (D-075, D-078, D-079).

    uv run python -m gymlab.audit.data_requirements run --stage p0 --workers 14
    uv run python -m gymlab.audit.data_requirements choose
    uv run python -m gymlab.audit.data_requirements run --stage grid --workers 14
    uv run python -m gymlab.audit.data_requirements report

How many experiments n and distinct ligands L does a version 3 world need before the horseshoe
recovers its active ligand descriptors, gets their signs, predicts and extrapolates to new
ligands? No real outcome is read: every world is a version 3 prior world on kraken phosphines
from the Shields two-gate domain (the 80 of D-086; the Shields and test ligands excluded; PI,
D-089), fitted and held-out ligands alike, so the study measures the regime worlds use.

**A world** (one per cell and seed, the same for every p0, so p0 values are compared on the same
worlds and the same rows):

- L + H kraken phosphines drawn without replacement (H = 12 held out for extrapolation; 6
  until D-087);
- version 3 prior parameters over them (Student-t and GP ligand corrections at the prior's
  scale, base and solvent slopes, conditions);
- the ligand slopes replaced by the truth: k of the 20 candidates active, each with a turnover
  slope s·(0.25 + |Normal(0, 0.5)|) per IQR (s a random sign), a side slope equal to that plus
  Normal(0, 0.375) (D-034), and no deactivation slope; the other 20 − k slopes exactly zero;
- bounded noise with σ_tot = 4% ("low", the prior's median) or 8% ("high"), w = 1/7.

**A fit**: n designs drawn at random from the L ligands' grid, measured once (failed runs
dropped, results below the detection limit read as 0), fitted by the version 3 model with the
base structure (structure selection is not studied here) and the horseshoe at p0, through the
DataGuard. Measured, over accepted fits:

- **recovery**: the selected descriptors (``select.selected_descriptors``: 80% interval
  excluding zero, at most four; D-078) against the active ones: precision and recall;
- **sign recall**: the share of active descriptors selected with the true sign;
- **ranking** (grid and component stages; D-081): each ligand slope's 80% interval and median
  (``select.slope_summary``), and the AUC of the active against the inactive descriptors by
  |median| / interval width, beside ARD's (``audit.ard_comparison``);
- **mechanistic share**: the recovered share (``protocol.mechanistic_share``) and the world's
  own (``dials.descriptor_share``), on the L ligands' grid;
- **M1**: Spearman ρ between the posterior mean yield and the measured yield on the L ligands'
  designs outside the calibration rows;
- **new ligands**: the same ρ on the H held-out ligands' grid, their corrections drawn as in the
  extended test (``validate.extended.extend_new_levels``): the extrapolation kraken worlds need.

**Stages.** ``p0``: L = 12, n = 50, both noise levels, k = 1, 2, 4, 8, p0 = 1, 2, 4, ten seeds
(240 fits). ``choose`` applies D-078's rule: for each p0, the mean new-ligand ρ for each k over
seeds and noise levels, then the worst over k; the best worst case wins; p0 values whose worst
case lies within one standard error of the best one's tie, and ties go to the mean sign recall,
then to the smaller p0. ``grid``: L = 6, 12, 24, 48; k = 1, 2, 4, 8; n = 100, 400, 800, at
most half the world's grid, so no 800 at L = 6 (n = 25 retired by the PI, D-085); both noise
levels; ten seeds; the chosen p0 (880 fits). ``components`` (PI, D-080): worlds with the ligand
alone or with the ligand and the base, at L = 12, every n of 25, 50, 100, 200 and 400 up to half
the world's grid, k = 1, 2, 4, 8, both noise levels, ten seeds (480 fits); the three-component
worlds are the p0 stage's and the grid's. Results are resumable, one JSON file per fit.

    uv run python -m gymlab.audit.data_requirements run --stage components --workers 14
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import zlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from gymlab.parallel import run_tasks, short_error

os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")  # before PyTensor loads, as the other runners

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "processed" / "data_requirements"
REPORT = ROOT / "reports" / "phase1_data_requirements_arm_b.md"
CONFIG = "shields_direct_arylation"
SEED = 20261128
H_NEW = 12  # held-out kraken ligands per world (6 until 28 Nov 2026; PI, D-087)
NOISE = {"low": 4.0, "high": 8.0}  # σ_tot, yield % at p = 0.5 (bounded form)
NOISE_W = 1.0 / 7.0
SLOPE_MIN, SLOPE_SD = 0.25, 0.5  # |active slope| = 0.25 + |Normal(0, 0.5)| per IQR
SEEDS = 10
DRAWS = 200  # posterior draws for the predictions
P0_CELL = {"L": 12, "n": 50}
P0_VALUES = (1, 2, 4)
K_VALUES = (1, 2, 4, 8)
GRID = {"L": (6, 12, 24, 48), "n": (100, 400, 800)}
# n = 25 was the grid's smallest size until 28 Nov 2026; the PI replaced it by 800 (D-085). Its
# finished fits are kept and reported; no new n = 25 fit runs.
GRID_RETIRED_N = (25,)
M1_MIN, SIGN_RECALL_MIN = 0.6, 0.8  # the plan's M1 level and D-061's sign recall
# The component stage (PI, D-080): the ligand alone, or the ligand and the base, at L = 12; every
# n up to half the world's grid (the validation plan's cap, D-056). Three components are the
# p0 stage and the grid's L = 12 row.
COMPONENT_SETS = {1: ("ligand",), 2: ("ligand", "base"), 3: ("ligand", "base", "solvent")}
COMPONENT_N = (25, 50, 100, 200, 400)
COMPONENT_L = 12
CONDITION_DESIGNS = 9  # 3 concentrations × 3 temperatures
DESIGNS_PER_LIGAND = 4 * 4 * CONDITION_DESIGNS  # bases × solvents × conditions


def key_of(t: dict[str, Any]) -> str:
    comp = f"_c{t['components']}" if t.get("components", 3) != 3 else ""
    return (f"{t['stage']}_L{t['L']}{comp}_k{t['k']}_n{t['n']}_{t['noise']}_p{t['p0']:g}"
            f"_{t['i']:02d}")  # fmt: skip


def world_seed(t: dict[str, Any]) -> int:
    """The world's seed: from the cell and the seed index, not from p0 or the stage."""
    comp = f"_c{t['components']}" if t.get("components", 3) != 3 else ""
    cell = f"L{t['L']}{comp}_k{t['k']}_n{t['n']}_{t['noise']}_{t['i']}"
    return SEED + zlib.crc32(cell.encode()) % 1_000_000


def component_cells() -> list[tuple[int, int]]:
    """(components, n) of the component stage: n at most half of the world's grid."""
    out = []
    for c in (1, 2):
        designs = COMPONENT_L * 4 ** (c - 1) * CONDITION_DESIGNS
        out += [(c, n) for n in COMPONENT_N if n <= designs / 2]
    return out


def grid_allows(L: int, n: int) -> bool:
    """A grid cell runs only if n is at most half the world's grid (as the component stage)."""
    return n <= L * DESIGNS_PER_LIGAND / 2


def retired_grid_tasks(p0: float) -> list[dict[str, Any]]:
    """The grid's retired n = 25 fits (D-085): their keys, for the records already written."""
    return [{"stage": "grid", "L": L, "k": k, "n": n, "noise": noise, "p0": float(p0), "i": i}
            for L in GRID["L"] for k in K_VALUES for n in GRID_RETIRED_N for noise in NOISE
            for i in range(SEEDS)]  # fmt: skip


def tasks(stage: str, p0: float | None = None) -> list[dict[str, Any]]:
    """Every fit of a stage, in a fixed order."""
    if stage == "p0":
        cells = [(P0_CELL["L"], k, P0_CELL["n"], noise, float(p))
                 for p in P0_VALUES for k in K_VALUES for noise in NOISE]  # fmt: skip
    elif stage == "grid":
        if p0 is None:
            raise ValueError("the grid runs at the chosen p0: run `choose` first")
        cells = [(L, k, n, noise, float(p0)) for L in GRID["L"] for k in K_VALUES
                 for n in GRID["n"] if grid_allows(L, n) for noise in NOISE]  # fmt: skip
    elif stage == "components":
        if p0 is None:
            raise ValueError("the component stage runs at the chosen p0: run `choose` first")
        return [{"stage": stage, "L": COMPONENT_L, "components": c, "k": k, "n": n,
                 "noise": noise, "p0": float(p0), "i": i}
                for c, n in component_cells() for k in K_VALUES for noise in NOISE
                for i in range(SEEDS)]  # fmt: skip
    else:
        raise ValueError(f"unknown stage {stage!r}")
    return [{"stage": stage, "L": L, "k": k, "n": n, "noise": noise, "p0": p, "i": i}
            for L, k, n, noise, p in cells for i in range(SEEDS)]  # fmt: skip


def reduced_config(components: int) -> Any:
    """The configuration with only the first ``components`` of ligand, base and solvent; every
    reference to a dropped factor (matching pairs, residual levels and pairs, the base's
    off-cycle reservoir, literature signs) removed with it."""
    from gymlab.config.loader import read_yaml
    from gymlab.config.schema import ChemistryConfig

    keep = set(COMPONENT_SETS[components])
    raw = read_yaml(ROOT / "configs" / "chemistry" / f"{CONFIG}.yaml")
    drop = {n for n, f in raw["factors"].items() if f["role"] == "component" and n not in keep}
    for n in drop:
        del raw["factors"][n]
    ops = raw.get("operators", {})
    if "pairwise_matching" in ops:
        pairs = [p for p in ops["pairwise_matching"].get("pairs", []) if not set(p) & drop]
        if pairs:
            ops["pairwise_matching"]["pairs"] = pairs
        else:
            del ops["pairwise_matching"]
    if "structured_residual" in ops:
        sr = ops["structured_residual"]
        sr["levels"] = [lv for lv in sr.get("levels", []) if lv not in drop]
        sr["pairs"] = [p for p in sr.get("pairs", []) if not set(p) & drop]
    off = raw["modules"].get("off_cycle")
    if isinstance(off, dict) and off.get("component") in drop:
        raw["modules"]["off_cycle"] = "off"
    for key in ("literature_signs", "signs"):
        raw[key] = {k: v for k, v in raw.get(key, {}).items()
                    if k.split(":")[1].split(".")[0] not in drop}  # fmt: skip
    raw.pop("alternative_descriptors", None)
    return ChemistryConfig.model_validate(raw)


def context() -> dict[str, Any]:
    from gymlab.calibrate.priors import load_priors
    from gymlab.config import load_config
    from gymlab.worlds.ligands import catalogue
    from gymlab.worlds.sampler import shields_encoder

    cfg = load_config(ROOT / "configs" / "chemistry" / f"{CONFIG}.yaml")
    cat = catalogue(cfg)
    # every Arm B ligand, fitted or held out, from the Shields two-gate domain (PI, D-089): the
    # 80 in-domain kraken ligands, never a Shields ligand, never a test ligand (D-086)
    pool = sorted(e for e in cat.z.index if cat.inside[e] and e not in cat.original.values())
    return {"cfg": cfg, "priors": load_priors(cfg.chemistry), "cat": cat, "pool": pool,
            "z_other": shields_encoder(cfg).z_tables}  # fmt: skip


def with_ligands(cfg: Any, cat: Any, z_other: dict[str, Any],
                 entries: list[str]) -> tuple[Any, Any]:  # fmt: skip
    """The configuration and encoder with the ligand factor's levels replaced by ``entries``."""
    from gymlab.worlds.design import DesignEncoder

    f = cat.factor
    factors = dict(cfg.factors)
    factors[f] = factors[f].model_copy(update={"levels": list(entries)})
    c = cfg.model_copy(update={"factors": factors})
    z = dict(z_other)
    z[f] = cat.z.loc[list(entries), list(cat.descriptors)]
    return c, DesignEncoder(c, z)


def plant(params: Any, refs: tuple[str, ...], factor: str, k: int, side_sd: float,
          rng: np.random.Generator) -> tuple[Any, list[str], dict[str, float]]:  # fmt: skip
    """The truth's ligand slopes: k active descriptors, every other ligand slope zero."""
    import jax.numpy as jnp

    beta = np.asarray(params.lfer.beta, dtype=float).copy()
    cols = [m for m, r in enumerate(refs) if r.startswith(f"{factor}.")]
    procs = params.processes
    beta[:, cols] = 0.0
    active = sorted(int(c) for c in rng.choice(cols, size=k, replace=False))
    truth = {}
    for c in active:
        b = float(rng.choice([-1.0, 1.0]) * (SLOPE_MIN + abs(rng.normal(0.0, SLOPE_SD))))
        beta[procs.index("cat"), c] = b
        if "side" in procs:
            beta[procs.index("side"), c] = b + float(rng.normal(0.0, side_sd))
        truth[refs[c]] = b
    lfer = params.lfer._replace(beta=jnp.asarray(beta))
    return replace(params, lfer=lfer), [refs[c] for c in active], truth


def first_levels(params: Any, factor: str, n: int) -> Any:
    """The truth on the first ``n`` levels of ``factor`` only (its effects on those levels)."""
    level = dict(params.level_effects)
    level[factor] = level[factor][:n]
    pair = {}
    for (a, b), eff in params.pair_effects.items():
        pair[(a, b)] = eff[:n] if a == factor else (eff[:, :n] if b == factor else eff)
    return replace(params, level_effects=level, pair_effects=pair)


def world_and_data(t: dict[str, Any], c: dict[str, Any]) -> dict[str, Any]:
    """The cell's world, its measured grid and the calibration rows (independent of p0)."""
    from gymlab.audit.gate_recovery import _observed
    from gymlab.worlds.design import candidate_pool
    from gymlab.worlds.sampler import make_world, sample_prior_params

    cat, priors = c["cat"], c["priors"]
    n_comp = int(t.get("components", 3))
    cfg = c["cfg"] if n_comp == 3 else reduced_config(n_comp)
    z_other = {f: z for f, z in c["z_other"].items() if f in cfg.factors}
    ws = world_seed(t)
    rng = np.random.default_rng(np.random.SeedSequence([ws, 0xB]))
    entries = [str(e) for e in rng.choice(c["pool"], size=t["L"] + H_NEW, replace=False)]
    cfg_all, enc_all = with_ligands(cfg, cat, z_other, entries)
    cfg_l, enc_l = with_ligands(cfg, cat, z_other, entries[: t["L"]])
    params = sample_prior_params(cfg_all, enc_all, ws, priors)
    side_sd = float(priors.raw["beta"].get("side_delta_sd", 0.0))
    params, active, truth = plant(params, enc_all.descriptor_names, cat.factor, t["k"], side_sd,
                                  rng)  # fmt: skip
    params = replace(params, noise=replace(params.noise, sigma_abs=NOISE[t["noise"]],
                                           sigma_rel=NOISE_W))  # fmt: skip
    designs = candidate_pool(cfg_all)
    y_all = _observed(make_world(cfg_all, params, enc_all, draw_index=-1, seed=ws), designs, 0)
    in_l = designs[cat.factor].isin(entries[: t["L"]]).to_numpy()
    d_l = designs[in_l].reset_index(drop=True)
    rows = np.sort(rng.choice(len(d_l), size=t["n"], replace=False))
    y_l = y_all[in_l]
    cal = [int(r) for r in rows if np.isfinite(y_l[r])]  # failed runs are dropped
    return {"ws": ws, "entries": entries, "cfg_all": cfg_all, "enc_all": enc_all,
            "cfg_l": cfg_l, "enc_l": enc_l, "params": params, "active": active, "truth": truth,
            "d_l": d_l, "y_l": y_l, "d_new": designs[~in_l].reset_index(drop=True),
            "y_new": y_all[~in_l], "cal": cal}  # fmt: skip


def auc(score: dict[str, float], active: list[str]) -> float:
    """The AUC of the active descriptors against the inactive ones, ranked by ``score`` (NaN
    unless both kinds are present)."""
    from sklearn.metrics import roc_auc_score

    refs = sorted(score)
    labels = [r in active for r in refs]
    if all(labels) or not any(labels):
        return float("nan")
    return float(roc_auc_score(labels, [score[r] for r in refs]))


def slope_scores(summary: dict[str, tuple[float, float, float]], factor: str,
                 active: list[str]) -> tuple[dict[str, list[float]], float]:  # fmt: skip
    """The factor's slopes (lower end, median, upper end of the 80% interval) and the AUC of
    the active against the inactive ones by |median| / interval width (D-081), as ARD's AUC
    ranks |effect| / sd."""
    slopes = {r: list(v) for r, v in summary.items() if r.startswith(f"{factor}.")}
    score = {r: abs(m) / (hi - lo) if hi > lo else 0.0 for r, (lo, m, hi) in slopes.items()}
    return slopes, auc(score, active)


def ligand_scores(pred: np.ndarray, measured: np.ndarray, ligand: np.ndarray) -> dict[str, Any]:
    """The held-out ligands ranked by their mean yield over their designs (PI, D-087).

    ``ligand_rho``: Spearman rho between each held-out ligand's predicted and measured mean yield
    (failed runs left out of the measured mean). ``best_ligand_hit``: the predicted best ligand
    is the measured best (chance 1 / the number of ligands). ``best_ligand_rank``: the measured
    rank of the predicted best, 1 being the best. Unlike ``new_ligand_rho``, base, solvent and
    conditions are averaged out, so only the ranking of the ligands themselves counts."""
    from scipy import stats

    names = sorted(set(ligand.tolist()))
    p, m = [], []
    for name in names:
        sel = ligand == name
        vals = measured[sel][np.isfinite(measured[sel])]
        p.append(float(np.mean(pred[sel])))
        m.append(float(np.mean(vals)) if vals.size else float("nan"))
    pa, ma = np.asarray(p), np.asarray(m)
    ok = np.isfinite(pa) & np.isfinite(ma)
    pa, ma = pa[ok], ma[ok]
    if pa.size < 3:
        return {"ligand_rho": float("nan"), "best_ligand_hit": float("nan"),
                "best_ligand_rank": float("nan"), "held_out": int(pa.size)}  # fmt: skip
    rank = int(np.sum(ma > ma[int(np.argmax(pa))])) + 1
    return {"ligand_rho": float(stats.spearmanr(pa, ma).statistic),
            "best_ligand_hit": rank == 1, "best_ligand_rank": rank,
            "held_out": int(pa.size)}  # fmt: skip


def run_one(t: dict[str, Any]) -> dict[str, Any]:
    """One world, one fit, one record."""
    from scipy import stats

    from gymlab.calibrate.fit import fit
    from gymlab.calibrate.guard import DataGuard
    from gymlab.calibrate.model import model_spec
    from gymlab.calibrate.priors import PriorSpec
    from gymlab.calibrate.select import selected_descriptors, slope_summary
    from gymlab.validate.protocol import mechanistic_share, posterior_draws
    from gymlab.worlds.dials import descriptor_share

    start = time.perf_counter()
    c = context()
    w = world_and_data(t, c)
    factor, cal, d_l, y_l = c["cat"].factor, w["cal"], w["d_l"], w["y_l"]
    guard = DataGuard.build(f"arm_b_{key_of(t)}", calibration=cal,
                            validation=sorted(set(range(len(d_l))) - set(cal)))  # fmt: skip
    raw = copy.deepcopy(c["priors"].raw)
    raw["beta"]["horseshoe"]["p0"] = float(t["p0"])
    pr = PriorSpec(raw)
    spec = model_spec(w["cfg_l"], w["enc_l"], pr)
    e_cal = w["enc_l"].encode(d_l.iloc[cal])
    idata, diag = fit(spec, pr, guard, cal, e_cal, y_l[cal], seed=w["ws"] + 7)
    active, truth = w["active"], w["truth"]
    picked = [r for r in selected_descriptors(spec, idata) if r.startswith(f"{factor}.")]
    slopes, ranking = slope_scores(slope_summary(spec, idata), factor, active)
    draws = posterior_draws(idata, DRAWS, w["ws"])
    b = np.stack([np.asarray(d["beta"])[spec.pidx("cat")] for d in draws])
    median = {r: float(np.median(b[:, spec.descriptor_names.index(r)])) for r in active}
    hits = set(picked) & set(active)
    e_l = w["enc_l"].encode(d_l)
    mu_l, mu_new = predict(pr, w, idata, draws, factor, dict(spec.heavy_tail).get(factor))
    val = np.setdiff1d(np.arange(len(d_l)), cal)
    ok_v, ok_n = np.isfinite(y_l[val]), np.isfinite(w["y_new"])
    return {
        **t, "key": key_of(t), "world_seed": w["ws"], "ligands": w["entries"],
        "active": active, "truth": truth, "n_cal": len(cal),
        "accepted": bool(diag.accepted), "rhat_max": float(diag.rhat_max),
        "divergences": int(diag.divergences), "selected": picked,
        "precision": len(hits) / len(picked) if picked else float("nan"),
        "recall": len(hits) / len(active),
        "sign_recall": float(np.mean([r in picked and np.sign(median[r]) == np.sign(truth[r])
                                      for r in active])),
        "share_true": float(descriptor_share(first_levels(w["params"], factor, t["L"]), e_l)),
        "share_fit": float(mechanistic_share(spec, draws, e_l)),
        "M1": float(stats.spearmanr(mu_l[val][ok_v], y_l[val][ok_v]).statistic),
        "new_ligand_rho": float(stats.spearmanr(mu_new[ok_n], w["y_new"][ok_n]).statistic),
        **ligand_scores(mu_new, w["y_new"], w["d_new"][factor].to_numpy()),
        "slopes": slopes, "auc": ranking,
        "seconds": time.perf_counter() - start,
    }  # fmt: skip


def predict(priors: Any, w: dict[str, Any], idata: Any, draws: list[dict[str, np.ndarray]],
            factor: str, nu: float | None) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Posterior mean yields on the fitted ligands' grid and on the held-out ligands' grid, from
    the model over all L + H ligands (the fitted ligands first), the new ligands' standardised
    parts drawn from the prior as in the extended test."""
    import arviz as az
    import pandas as pd
    import pymc as pm

    from gymlab.calibrate.model import build_model, model_spec
    from gymlab.validate.extended import extend_new_levels

    spec_all = model_spec(w["cfg_all"], w["enc_all"], priors)
    free = [k for k in draws[0] if k in idata.posterior.data_vars]
    stacked = {k: np.stack([d[k] for d in draws]) for k in free}
    rng = np.random.default_rng(np.random.SeedSequence([w["ws"], 0xE7]))
    stacked = extend_new_levels(stacked, factor, H_NEW, rng, nu)
    thinned = az.from_dict(posterior={k: v[None] for k, v in stacked.items()})
    d_l, cal = w["d_l"], w["cal"]
    pool = w["enc_all"].encode(pd.concat([d_l, w["d_new"]], ignore_index=True))
    e_cal = w["enc_all"].encode(d_l.iloc[cal])
    with build_model(spec_all, priors, e_cal, y=w["y_l"][cal], pool=pool):
        pp = pm.sample_posterior_predictive(thinned, var_names=["mu_pool"], progressbar=False,
                                            compile_kwargs={"mode": "JAX"},
                                            random_seed=w["ws"])  # fmt: skip
    mu = np.asarray(pp.posterior_predictive["mu_pool"].values[0]).mean(axis=0)
    return mu[: len(d_l)], mu[len(d_l) :]


def _worker(t: dict[str, Any]) -> str:
    return json.dumps(run_one(t), default=float)


def records(stage: str) -> list[dict[str, Any]]:
    folder = OUT / stage
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]


def chosen_p0() -> float | None:
    path = OUT / "p0_choice.json"
    return float(json.loads(path.read_text(encoding="utf-8"))["p0"]) if path.exists() else None


def only_L(ts: list[dict[str, Any]], L: int | None) -> list[dict[str, Any]]:
    """The tasks with L ligands, or all of them (``L`` None): the design-settling subset first
    (PI, D-091)."""
    return ts if L is None else [t for t in ts if t["L"] == L]


def run(stage: str, workers: int, limit: int | None = None, L: int | None = None) -> None:
    folder = OUT / stage
    folder.mkdir(parents=True, exist_ok=True)
    todo = [t for t in only_L(tasks(stage, chosen_p0() if stage != "p0" else None), L)
            if not (folder / f"{key_of(t)}.json").exists()]  # fmt: skip
    if limit is not None:
        todo = todo[:limit]
    print(f"{len(todo)} fits to run ({stage})", flush=True)
    for task, line, error in run_tasks(_worker, todo, workers):
        name = key_of(task)
        if error is not None:  # kept visible beside the results; a rerun retries it (D-059)
            (folder / f"{name}.error.txt").write_text(error, encoding="utf-8")
            print(f"{name}: ERROR {short_error(error)}", flush=True)
            continue
        (folder / f"{name}.json").write_text(line, encoding="utf-8")
        (folder / f"{name}.error.txt").unlink(missing_ok=True)
        rec = json.loads(line)
        print(f"{name}: accepted={rec['accepted']} new-ligand rho={rec['new_ligand_rho']:.2f} "
              f"({rec['seconds']:.0f} s)", flush=True)  # fmt: skip


def _cell(rs: list[dict[str, Any]]) -> str:
    """Mean M1 / sign recall / new-ligand ρ over the accepted fits, with the acceptance;
    bold where M1 and sign recall both reach their levels."""
    ok = [r for r in rs if r["accepted"]]
    if not ok:
        return f"— (0/{len(rs)})"
    m1 = _mean_se([r["M1"] for r in ok])[0]
    sr = _mean_se([r["sign_recall"] for r in ok])[0]
    nl = _mean_se([r["new_ligand_rho"] for r in ok])[0]
    text = f"{m1:.2f} / {sr:.2f} / {nl:.2f} ({len(ok)}/{len(rs)})"
    return f"**{text}**" if m1 >= M1_MIN and sr >= SIGN_RECALL_MIN else text


def _ligand_cell(rs: list[dict[str, Any]]) -> str:
    """Mean ligand rho / share of fits whose predicted best ligand is the measured best, over the
    accepted fits that carry the measure (D-087)."""
    ok = [r for r in rs if r["accepted"] and np.isfinite(r.get("ligand_rho", float("nan")))]
    if not ok:
        return "—"
    rho = float(np.mean([r["ligand_rho"] for r in ok]))
    hit = float(np.mean([bool(r["best_ligand_hit"]) for r in ok]))
    return f"{rho:.2f} / {hit:.2f} ({len(ok)})"


def _mean_se(values: list[float]) -> tuple[float, float, int]:
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), 0
    se = float(np.std(v, ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("inf")
    return float(v.mean()), se, int(v.size)


def choose(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """D-078's rule over the p0 stage's accepted fits (see the module docstring)."""
    acc = [r for r in recs if r["stage"] == "p0" and r["accepted"]]
    table: dict[float, dict[str, Any]] = {}
    for p in P0_VALUES:
        mine = [r for r in acc if float(r["p0"]) == float(p)]
        per_k = {k: _mean_se([r["new_ligand_rho"] for r in mine if r["k"] == k])
                 for k in K_VALUES}  # fmt: skip
        # a k with no accepted fit is the worst case possible: p0 cannot be shown to work there
        worst_k = min(K_VALUES, key=lambda k: per_k[k][0] if per_k[k][2] else -np.inf)
        worst, se, _ = per_k[worst_k]
        table[float(p)] = {"per_k": per_k, "worst_k": worst_k,
                           "worst": worst if per_k[worst_k][2] else -np.inf, "worst_se": se,
                           "sign_recall": _mean_se([r["sign_recall"] for r in mine])[0],
                           "accepted_fits": len(mine)}  # fmt: skip
    best = max(table, key=lambda p: table[p]["worst"])
    margin = table[best]["worst_se"] if np.isfinite(table[best]["worst_se"]) else 0.0
    tied = [p for p in table if table[best]["worst"] - table[p]["worst"] <= margin]
    pick = sorted(tied, key=lambda p: (-np.nan_to_num(table[p]["sign_recall"], nan=-1.0), p))[0]
    return {"p0": pick, "best_worst_case": best, "tied": sorted(tied), "table": table}


def write_choice() -> dict[str, Any]:
    recs = records("p0")
    expected = len(tasks("p0"))
    if len(recs) < expected:
        raise SystemExit(f"the p0 stage has {len(recs)} of {expected} fits: finish it first")
    out = choose(recs)
    (OUT / "p0_choice.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return out


def report() -> str:
    lines = ["# Data-requirements study, Arm B: simulated worlds (D-075, D-078, D-079)", "",
             "Generated by `uv run python -m gymlab.audit.data_requirements report`; do not "
             "edit by hand. Version 3 prior worlds on the kraken phosphines of the Shields "
             "two-gate domain (D-086, D-089; the Shields and test ligands excluded); no real "
             "outcome was read. Means over accepted fits.", ""]  # fmt: skip
    p0_recs = records("p0")
    if p0_recs:
        ch = choose(p0_recs)
        lines += ["## p0 (12 ligands, 50 experiments; D-078's minimax rule)", "",
                  "| p0 | " + " | ".join(f"k = {k}: new-ligand ρ" for k in K_VALUES)
                  + " | worst case | sign recall | fits accepted |",
                  "| --- |" + " --- |" * (len(K_VALUES) + 3)]  # fmt: skip
        for p, row in ch["table"].items():
            cells = [f"{m:.2f} ± {s:.2f} ({n})" if n else "—" for m, s, n in row["per_k"].values()]
            mine = [r for r in p0_recs if float(r["p0"]) == p]  # every fit, accepted or not
            acc = sum(1 for r in mine if r["accepted"])
            worst = f"{row['worst']:.2f} (k = {row['worst_k']})"
            tail = f" | {worst} | {row['sign_recall']:.2f} | {acc}/{len(mine)} |"
            lines.append(f"| {p:g} | " + " | ".join(cells) + tail)
        lines += ["", f"**Chosen p0 = {ch['p0']:g}** (best worst case: p0 = "
                  f"{ch['best_worst_case']:g}; within one standard error: "
                  f"{', '.join(f'{p:g}' for p in ch['tied'])}).", ""]  # fmt: skip
        lines += ["Acceptance and recovery, all p0 together (the version 3 rule: rejected on any "
                  "divergence, R-hat above 1.01, ESS below 400 or E-BFMI at most 0.3, after one "
                  "refit at double length for a near miss, D-080):", "",
                  "| k | accepted | recall | precision (fits that select) | fits selecting any "
                  "| share true | share fitted | M1 |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]  # fmt: skip
        for k in K_VALUES:
            at_k = [r for r in p0_recs if r["k"] == k]
            ok = [r for r in at_k if r["accepted"]]
            if not ok:
                lines.append(f"| {k} | 0/{len(at_k)} | — | — | — | — | — | — |")
                continue

            def m(key: str, rs: list[dict[str, Any]] = ok) -> str:
                return f"{_mean_se([r[key] for r in rs])[0]:.2f}"

            some = [r for r in ok if r["selected"]]
            prec = m("precision", some) if some else "—"
            lines.append(f"| {k} | {len(ok)}/{len(at_k)} | {m('recall')} | {prec} | "
                         f"{len(some)}/{len(ok)} | {m('share_true')} | {m('share_fit')} | "
                         f"{m('M1')} |")  # fmt: skip
        lines.append("")
    grid = records("grid")
    if grid:
        lines += ["## Recommendation table (the chosen p0)", "",
                  f"Cells: mean M1 / sign recall / new-ligand ρ; **bold** where M1 ≥ {M1_MIN} "
                  f"and sign recall ≥ {SIGN_RECALL_MIN}.", "",
                  "| L | n | " + " | ".join(f"k = {k}" for k in K_VALUES) + " |",
                  "| --- | --- |" + " --- |" * len(K_VALUES)]  # fmt: skip
        for L in GRID["L"]:
            sizes = sorted({n for n in GRID["n"] if grid_allows(L, n)}
                           | {r["n"] for r in grid if r["L"] == L})  # fmt: skip
            for n in sizes:
                cells = [_cell([r for r in grid if (r["L"], r["n"], r["k"]) == (L, n, k)])
                         for k in K_VALUES]  # fmt: skip
                tag = " (retired, D-085)" if n in GRID_RETIRED_N else ""
                lines.append(f"| {L} | {n}{tag} | " + " | ".join(cells) + " |")
        lines.append("")
    if grid:
        lines += ["## New ligands, ranked by mean yield (the chosen p0; PI, D-087)", "",
                  f"Cells: mean ligand ρ (predicted against measured mean yield of each of the "
                  f"{H_NEW} held-out ligands) / share of fits whose predicted best ligand is the "
                  f"measured best (chance 1/{H_NEW}), with the number of accepted fits. Rows "
                  "without the measure predate it.", "",
                  "| L | n | " + " | ".join(f"k = {k}" for k in K_VALUES) + " |",
                  "| --- | --- |" + " --- |" * len(K_VALUES)]  # fmt: skip
        for L in GRID["L"]:
            sizes = sorted({n for n in GRID["n"] if grid_allows(L, n)}
                           | {r["n"] for r in grid if r["L"] == L})  # fmt: skip
            for n in sizes:
                cells = [_ligand_cell([r for r in grid if (r["L"], r["n"], r["k"]) == (L, n, k)])
                         for k in K_VALUES]  # fmt: skip
                lines.append(f"| {L} | {n} | " + " | ".join(cells) + " |")
        lines.append("")
    comp = records("components")
    if comp:
        p0c = chosen_p0()
        three = [r for r in grid if r["L"] == COMPONENT_L] + [
            r for r in p0_recs if p0c is not None and float(r["p0"]) == p0c
        ]
        rows = comp + [dict(r, components=3) for r in three]
        lines += [f"## How many points for how many components ({COMPONENT_L} ligands, the "
                  "chosen p0; PI, D-080)", "",
                  "Components: the ligand alone; with the base; with the base and the solvent "
                  "(the grid's and the p0 stage's worlds). Cells as above; n is capped at half "
                  "the world's grid.", "",
                  "| components | n | " + " | ".join(f"k = {k}" for k in K_VALUES) + " |",
                  "| --- | --- |" + " --- |" * len(K_VALUES)]  # fmt: skip
        for c in (1, 2, 3):
            for n in sorted({r["n"] for r in rows if r.get("components", 3) == c}):
                at = [r for r in rows if r.get("components", 3) == c and r["n"] == n]
                cells = [_cell([r for r in at if r["k"] == k]) for k in K_VALUES]
                lines.append(f"| {c} | {n} | " + " | ".join(cells) + " |")
        lines.append("")
    text = "\n".join(lines)
    REPORT.write_text(text, encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.audit.data_requirements")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--stage", choices=("p0", "grid", "components"), required=True)
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--limit", type=int, default=None, help="run at most this many fits")
    r.add_argument("--L", type=int, default=None, help="only the cells with this many ligands")
    sub.add_parser("choose")
    sub.add_parser("report")
    args = parser.parse_args(argv)
    if args.cmd == "run":
        if args.stage != "p0" and chosen_p0() is None:
            print("run `choose` after the p0 stage first", file=sys.stderr)
            return 2
        run(args.stage, args.workers, args.limit, args.L)
    elif args.cmd == "choose":
        out = write_choice()
        print(f"p0 = {out['p0']:g} (tied: {out['tied']})")
    else:
        report()  # the console may not encode ρ (Windows): the file is the result
        print(f"wrote {REPORT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
