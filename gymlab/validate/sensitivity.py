"""Reference fit and sensitivity analyses (EXECUTION_PLAN.md, Section 6.8; P1.8).

    uv run python -m gymlab.validate.sensitivity reference --version 1
    uv run python -m gymlab.validate.sensitivity run --version 1 --workers 8
    uv run python -m gymlab.validate.sensitivity report --version 1

**Reference fit.** The model on all 1,728 Shields points, with the structure selected most
often at n_cal = 50 in validation version ``--version`` (selection by cross-validation on the
full grid would need some 50 fits of 1,728 rows; D-041). It provides the development world and
never enters validation claims (R3). Its posterior goes to data/processed/reference_fit/.

**Sensitivity runs.** Each variant is fitted to 20 of the n_cal = 50 subsamples (random and
space-filling 00–09), with the structure each subsample selected in version ``--version``
held fixed, and scored with the same metrics. The report lists which metric medians move by
more than 0.05 against version ``--version`` on the same subsamples. Variants: noise priors
halved and doubled; gate off; all slopes unsigned (D-047); detection limit ℓ at 0.5% and 2%
(1% is the base); the alternative descriptor set of the configuration
(``alternative_descriptors``; version 2: ligand HOMO for Vmin, solvent dielectric only; version
3 lists none and skips the variant, PI, D-078); and template T2, which the configuration fixes
to T1 (D-039).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from gymlab.parallel import run_tasks, short_error
from gymlab.validate.protocol import (
    COMPONENTS,
    CONFIG,
    DESIGN,
    OUT,
    POSTERIOR_DRAWS,
    ROOT,
    _context,
    _subset,
    posterior_draws,
    predict,
)

# no_descriptors: D-049's one-hot control, added after the others (D-073); last, so the
# earlier variants keep their seeds
VARIANTS = ("noise_half", "noise_double", "gate_off", "literature", "lod_0.5", "lod_2",
            "alt_descriptors", "template_T2", "no_descriptors")  # fmt: skip
SUBSAMPLES = [f"n50_{kind}_{i:02d}" for kind in ("random", "spacefill") for i in range(10)]
MOVE = 0.05
REF_OUT = ROOT / "data" / "processed" / "reference_fit"
LN2 = float(np.log(2.0))


def structure_of(rec: dict[str, Any]) -> dict[str, Any]:
    ch = rec["selection"]["changes"]
    gates = tuple((g[0], float(g[1]), tuple(g[2]), float(g[3]), float(g[4]))
                  for g in ch.get("extra_gates", ()))  # fmt: skip
    return {"matching": tuple(tuple(p) for p in ch["matching"]),
            "product_inhibition": ch["product_inhibition"], "off_cycle": ch["off_cycle"],
            "template": ch["template"], "extra_gates": gates}  # fmt: skip


def modal_structure(version: int) -> dict[str, Any]:
    recs = [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((OUT / f"v{version}").glob("n50_*.json"))]  # fmt: skip
    counts: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        if r["accepted"]:
            counts.setdefault(r["selection"]["structure"], []).append(r)
    label = max(counts, key=lambda k: len(counts[k]))
    return structure_of(counts[label][0])


def variant_context(name: str) -> dict[str, Any]:
    """The protocol context with one sensitivity change applied."""
    from gymlab.calibrate.model import model_spec
    from gymlab.calibrate.priors import PriorSpec
    from gymlab.descriptors.lookup import level_descriptors
    from gymlab.worlds.sampler import shields_encoder

    c = _context()
    raw = copy.deepcopy(c["priors"].raw)
    cfg = c["cfg"]
    if name in ("noise_half", "noise_double"):
        shift = -LN2 if name == "noise_half" else LN2
        keys = (("sigma_tot_lognormal",) if raw["noise"].get("form") == "bounded"
                else ("sigma_abs_lognormal", "sigma_rel_lognormal"))  # fmt: skip
        for k in keys:
            raw["noise"][k]["log_mu"] = float(raw["noise"][k]["log_mu"]) + shift
    if name.startswith("lod_"):
        # since D-056 the configuration's measurement.censor_low is the detection limit and the
        # priors' noise.lod must agree with it: change both (the variant failed on 27 Nov, D-063)
        lod = float(name.split("_")[1])
        raw["noise"]["lod"] = lod
        cfg = cfg.model_copy(
            update={"measurement": cfg.measurement.model_copy(update={"censor_low": lod})}
        )
    if name == "literature":  # the descriptor note's signs and gate, imposed before any fit
        cfg = cfg.with_literature()  # (version 2 leaves them out, D-052)
    if name == "alt_descriptors":
        if not cfg.alternative_descriptors:
            raise ValueError("alt_descriptors: the configuration lists no alternative_descriptors")
        factors = dict(cfg.factors)
        for comp, descs in cfg.alternative_descriptors.items():  # from the configuration (D-056)
            factors[comp] = factors[comp].model_copy(update={"descriptors": list(descs)})
        kept = {f"{c}.{d}" for c, f in factors.items() for d in f.descriptors}
        signs = {k: v for k, v in cfg.signs.items() if k.split(":")[1] in kept}
        cfg = cfg.model_copy(update={"factors": factors, "signs": signs})
        # lifecycle slopes follow the catalyst components' new descriptors (D-051)
        c["enc"] = shields_encoder(cfg)
        c["e_all"] = c["enc"].encode(c["grid"][DESIGN])
        c["levels"] = level_descriptors(cfg)
    if name == "no_descriptors":  # identities only, through the structured residuals (D-049)
        factors = {k: (f.model_copy(update={"descriptors": []}) if f.role == "component" else f)
                   for k, f in cfg.factors.items()}  # fmt: skip
        cfg = cfg.model_copy(update={"factors": factors, "signs": {}})
        c["enc"] = shields_encoder(cfg)
        c["e_all"] = c["enc"].encode(c["grid"][DESIGN])
        # c["levels"] keeps the real descriptors: M7b still asks whether the predicted level
        # means follow the measured descriptor trends
    priors = PriorSpec(raw)
    spec = model_spec(cfg, c["enc"], priors)
    if name == "gate_off":
        spec = replace(spec, gate=None)
    c.update({"cfg": cfg, "priors": priors, "spec": spec})
    return c


def run_variant(name: str, key: str, version: int, seed: int) -> dict[str, Any]:
    from gymlab.calibrate.fit import fit
    from gymlab.calibrate.guard import DataGuard
    from gymlab.validate.metrics import subsample_metrics

    base = json.loads((OUT / f"v{version}" / f"{key}.json").read_text(encoding="utf-8"))
    c = variant_context(name)
    st = structure_of(base)
    if name == "template_T2":
        st = {**st, "template": "T2", "product_inhibition": False}
    if name in ("gate_off", "literature"):  # no screened gates: none, or the literature gate
        st = {**st, "extra_gates": ()}
    spec = c["spec"].with_structure(**st)
    grid, e_all = c["grid"], c["e_all"]
    cal = list(base["rows"])
    n = len(grid)
    val_rows = sorted(set(range(n)) - set(cal))
    guard = DataGuard.build(f"{CONFIG}_sens_{name}_{key}", calibration=cal, validation=val_rows)
    y = grid["yield"].to_numpy(dtype=float)
    e_cal = _subset(e_all, cal)
    start = time.perf_counter()
    idata, diag = fit(spec, c["priors"], guard, cal, e_cal, y[cal], seed=seed)
    rec: dict[str, Any] = {"variant": name, "key": key, "accepted": diag.accepted,
                           "diagnostics": diag.__dict__, "structure": spec.structure_label,
                           "seconds": time.perf_counter() - start}  # fmt: skip
    if diag.accepted:
        val = np.zeros(n, dtype=bool)
        val[val_rows] = True
        draws = posterior_draws(idata, POSTERIOR_DRAWS, seed + 1)
        pred, _ = predict(spec, c["priors"], e_cal, y[cal], idata, draws, e_all, val, spec.lod,
                          seed + 2)  # fmt: skip
        rec["grey"] = subsample_metrics(grid, y, val, pred, spec.lod, COMPONENTS, c["levels"])
    return rec


def _worker(args: tuple[str, str, int, int]) -> str:
    return json.dumps(run_variant(*args), default=float)


def variants() -> tuple[str, ...]:
    """The variants the configuration runs: ``alt_descriptors`` only where it lists an
    alternative set (version 3 lists none, PI, D-078). Each variant keeps its index in
    ``VARIANTS``, so its seeds do not move."""
    from gymlab.config import load_config

    cfg = load_config(ROOT / "configs" / "chemistry" / f"{CONFIG}.yaml")
    return tuple(v for v in VARIANTS if v != "alt_descriptors" or cfg.alternative_descriptors)


def run(version: int, workers: int, seed: int) -> None:
    from gymlab.validate.protocol import check_version

    check_version(CONFIG, version)
    folder = OUT / f"v{version}" / "sensitivity"
    folder.mkdir(parents=True, exist_ok=True)
    applicable = variants()
    todo = [
        (v, k, version, seed + 100 * i + j)
        for i, v in enumerate(VARIANTS)
        if v in applicable
        for j, k in enumerate(SUBSAMPLES)
        if not (folder / f"{v}__{k}.json").exists()
    ]
    print(f"{len(todo)} variant fits to run", flush=True)
    for task, line, error in run_tasks(_worker, todo, workers):
        name = f"{task[0]}__{task[1]}"
        if error is not None:  # kept visible beside the results; a rerun retries it (D-059)
            (folder / f"{name}.error.txt").write_text(error, encoding="utf-8")
            print(f"{task[0]} {task[1]}: ERROR {short_error(error)}\n{error}", flush=True)
            continue
        rec = json.loads(line)
        (folder / f"{name}.json").write_text(line, encoding="utf-8")
        (folder / f"{name}.error.txt").unlink(missing_ok=True)
        print(f"{rec['variant']} {rec['key']}: accepted={rec['accepted']}", flush=True)


def worst_parameters(idata: Any, n: int = 12) -> dict[str, dict[str, Any]]:
    """The parameters with the largest R̂ and each chain's mean of them: which chains disagree,
    and about what (D-069). Per-design quantities (one value per row) are left out."""
    import arviz as az

    names = [v for v in idata.posterior.data_vars if idata.posterior[v][0, 0].size <= 200]
    diag = az.summary(idata, var_names=names, kind="diagnostics")
    worst = diag.sort_values("r_hat", ascending=False).head(n)
    chains = idata.posterior.sizes["chain"]
    means = [az.summary(idata.sel(chain=[c]), var_names=names, kind="stats")["mean"]
             for c in range(chains)]  # fmt: skip
    out: dict[str, dict[str, Any]] = {}
    stats = idata.sample_stats
    if "lp" in stats:  # do the chains that disagree fit the data equally well?
        lp = stats["lp"].values
        out["log_density"] = {"chain_means": [round(float(x), 1) for x in lp.mean(axis=1)],
                              "chain_sd": [round(float(x), 1) for x in lp.std(axis=1)]}  # fmt: skip
    return out | {str(k): {"r_hat": float(worst.loc[k, "r_hat"]),
                     "ess_bulk": float(worst.loc[k, "ess_bulk"]),
                     "chain_means": [round(float(m.loc[k]), 3) for m in means]}
            for k in worst.index}  # fmt: skip


REF_STARTS, REF_CHAINS, REF_GAP = 20, 8, 10.0


def reference_procedure(spec: Any, priors: Any, guard: Any, rows: list[int], enc: Any,
                        y: np.ndarray, seed: int) -> tuple[Any, Any, dict[str, Any]]:  # fmt: skip
    """Version 3's reference fit (D-075, change 4; pre-registered): the posterior mode from
    ``REF_STARTS`` seeded optimiser starts, ``REF_CHAINS`` chains started at the best one, and,
    if the chains still disagree, the split-chain rule. Chains are grouped by mean log density
    (a gap above ``REF_GAP`` separates groups); the best group is kept only if it lies at least
    ``REF_GAP`` above every other, otherwise the fit stays rejected and no fitted world is
    built from it (D-069: the gap was about 35 there)."""
    import pymc as pm

    from gymlab.calibrate.fit import diagnose, fit
    from gymlab.calibrate.model import build_model

    model = build_model(spec, priors, enc, y=y)
    names = [v.name for v in model.free_RVs]
    starts: list[float] = []
    best: dict[str, Any] | None = None
    best_lp = -np.inf
    with model:
        logp = model.compile_logp()
        base = model.initial_point()
        for k in range(REF_STARTS):
            r = np.random.default_rng(np.random.SeedSequence([seed, 0x5A, k]))
            start = {n: v + r.normal(0.0, 1.0, size=np.shape(v)) for n, v in base.items()}
            try:
                point = pm.find_MAP(start=start, progressbar=False, maxeval=5000)
                lp = float(logp({n: point[n] for n in base}))
            except Exception:  # a start that fails to optimise is recorded and skipped
                starts.append(float("nan"))
                continue
            starts.append(round(lp, 2))
            if lp > best_lp:
                best_lp, best = lp, point
    init = {n: best[n] for n in names} if best is not None else None
    idata, diag = fit(spec, priors, guard, rows, enc, y, seed=seed, chains=REF_CHAINS,
                      initvals=init)  # fmt: skip
    lp_chain = idata.sample_stats["lp"].values.mean(axis=1)
    order = np.argsort(-lp_chain)
    groups: list[list[int]] = [[int(order[0])]]
    for i in order[1:]:
        if lp_chain[groups[-1][-1]] - lp_chain[i] > REF_GAP:
            groups.append([int(i)])
        else:
            groups[-1].append(int(i))
    decision = "accepted" if diag.accepted else "rejected"
    if not diag.accepted and len(groups) > 1:
        top, nxt = groups[0], groups[1]
        if min(lp_chain[top]) - max(lp_chain[nxt]) >= REF_GAP and len(top) >= 2:
            kept = idata.sel(chain=sorted(top))
            names_d = [v for v in kept.posterior.data_vars if kept.posterior[v][0, 0].size <= 200]
            diag = diagnose(kept, names_d, exact=True)
            idata = kept
            state = "accepted" if diag.accepted else "still rejected"
            decision = f"best group of {len(top)} chains kept ({state})"
        else:
            decision = "rejected: no group clearly best"
    procedure = {"starts_logp": starts, "chain_logp": [round(float(x), 1) for x in lp_chain],
                 "groups": groups, "decision": decision}  # fmt: skip
    return idata, diag, procedure


def reference_fit(version: int, seed: int) -> Path:
    """All 1,728 points, modal structure of version ``version``; saves the posterior."""
    from gymlab.validate.protocol import CONFIG as SHIELDS
    from gymlab.validate.protocol import check_version

    check_version(SHIELDS, version)  # records and configuration must agree (D-052)
    from gymlab.calibrate.fit import fit
    from gymlab.calibrate.guard import DataGuard

    c = _context()
    spec = c["spec"].with_structure(**modal_structure(version))
    grid, e_all = c["grid"], c["e_all"]
    rows = list(range(len(grid)))
    guard = DataGuard.build(f"{CONFIG}_reference_fit", calibration=rows)
    y = grid["yield"].to_numpy(dtype=float)
    start = time.perf_counter()
    procedure: dict[str, Any] | None = None
    if version >= 3:  # D-075, change 4: several starts and the split-chain rule
        idata, diag, procedure = reference_procedure(spec, c["priors"], guard, rows, e_all, y,
                                                     seed)  # fmt: skip
    else:
        idata, diag = fit(spec, c["priors"], guard, rows, e_all, y, seed=seed)
    REF_OUT.mkdir(parents=True, exist_ok=True)
    draws = posterior_draws(idata, POSTERIOR_DRAWS, seed + 1)
    np.savez_compressed(REF_OUT / f"v{version}_posterior.npz",
                        **{k: np.stack([d[k] for d in draws]) for k in draws[0]})  # type: ignore[arg-type]  # fmt: skip
    meta = {"version": version, "structure": spec.structure_label,
            "changes": {k: (list(map(list, v)) if k == "matching" else v)
                        for k, v in modal_structure(version).items()},
            "accepted": diag.accepted, "diagnostics": diag.__dict__,
            "seconds": time.perf_counter() - start, "seed": seed,
            "worst_rhat": worst_parameters(idata), "procedure": procedure}  # fmt: skip
    path = REF_OUT / f"v{version}.json"
    path.write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")
    return path


def report(version: int) -> str:
    from gymlab.validate.report import evaluate

    folder = OUT / f"v{version}"
    base = {k: json.loads((folder / f"{k}.json").read_text(encoding="utf-8")) for k in SUBSAMPLES}
    ev0 = evaluate([r for r in base.values() if "grey" in r])
    keys = [("M1_spearman", "M1 ρ"), ("M2_top5_recall", "M2"), ("M5_coverage90", "M5"),
            ("M6_deadzone_auc", "M6"), ("M4_mae", "M4 (yield %)")]  # fmt: skip
    lines = ["## Sensitivity analyses (Section 6.8)", "",
             f"20 n_cal = 50 subsamples (random and space-filling 00–09), each with the "
             f"structure it selected in version {version}. Medians; **bold** marks a move of "
             f"more than {MOVE} from version {version} on the same subsamples (M4 in yield "
             "points: more than 5).", "",
             "| Variant | Fits accepted | " + " | ".join(k[1] for k in keys) + " | M3 in top 5% |",
             "| --- | --- | " + " | ".join("---" for _ in keys) + " | --- |",
             f"| version {version} | {ev0['n']}/20 | "
             + " | ".join(f"{ev0[k]['median']:.2f}" for k, _ in keys)
             + f" | {ev0['M3_share_top5']:.0%} |"]  # fmt: skip
    moved: list[str] = []
    applicable = variants()
    for v in VARIANTS:
        if v not in applicable:
            lines.append(f"| {v} | not part of this version | "
                         + " | ".join("—" for _ in keys) + " | — |")  # fmt: skip
            continue
        recs = [json.loads(p.read_text(encoding="utf-8"))
                for p in sorted((folder / "sensitivity").glob(f"{v}__*.json"))]  # fmt: skip
        if not recs:
            lines.append(f"| {v} | not run | " + " | ".join("—" for _ in keys) + " | — |")
            continue
        ev = evaluate([r for r in recs if "grey" in r])
        cells = []
        for k, label in keys:
            d = ev[k]["median"] - ev0[k]["median"]
            big = abs(d) > (5.0 if k == "M4_mae" else MOVE)
            if big:
                moved.append(f"{v}: {label} {d:+.2f}")
            cells.append(f"**{ev[k]['median']:.2f}**" if big else f"{ev[k]['median']:.2f}")
        acc = sum(r["accepted"] for r in recs)
        d3 = ev["M3_share_top5"] - ev0["M3_share_top5"]
        # from version 3 (D-075): flagged by count, a move of at least 3 subsamples; a share
        # over 12-17 fits moves 6-8 points per subsample, so 0.05 flagged single fits (D-064)
        if (abs(d3) * max(acc, 1) >= 3 - 1e-9) if version >= 3 else abs(d3) > MOVE:
            moved.append(f"{v}: M3 share {d3:+.0%}")
        lines.append(f"| {v} | {acc}/{len(recs)} | " + " | ".join(cells)
                     + f" | {ev['M3_share_top5']:.0%} |")  # fmt: skip
    lines += ["", "Metrics that move by more than the threshold: "
              + ("; ".join(moved) if moved else "none") + ".", ""]  # fmt: skip
    text = "\n".join(lines)
    (folder / "sensitivity.md").write_text(text, encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.validate.sensitivity")
    parser.add_argument("command", choices=("reference", "run", "report"))
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    if args.command == "reference":
        print(reference_fit(args.version, args.seed).read_text(encoding="utf-8"))
    elif args.command == "run":
        run(args.version, args.workers, args.seed)
    else:
        print(report(args.version))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
