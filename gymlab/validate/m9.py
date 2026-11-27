"""M9 optimiser behaviour (EXECUTION_PLAN.md, Section 7) and the GP-EI effort of the M10
fingerprint.

    uv run python -m gymlab.validate.m9 --version 1 --workers 8

GP-EI (batch 5, as in EDBO) and random search are replayed, 50 seeds each, on:

- the real grid, as a lookup of the measured yields;
- sampled dial-0 worlds: draw 0 of the posterior of each accepted fit among the first 20
  random n_cal = 50 subsamples of validation version ``--version`` (rejected fits are not
  used, so there may be fewer than 20). Each world is measured once over the full
  grid through ``World.measure`` (the agents' interface; failed runs off, p_fail = 0, so the
  lookup is complete like the real grid). Readings below the detection limit are 0.

Effort = experiments until the best observed yield reaches 90% of the landscape's maximum
(baselines.gpei). Pass (catalysis): the same ordering of strategies on the real grid and on
the worlds, and world-to-real ratio of median effort within 0.5–1.5 for each strategy. EDBO's
published GP-EI runs (batch 5; data/raw/shields_reference) are given beside them (R14).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from gymlab.parallel import run_tasks, short_error
from gymlab.validate.protocol import COMPONENTS, CONDITIONS, DESIGN, OUT, _context

SEEDS = 50
N_WORLDS = 20


def sampled_worlds(version: int) -> dict[str, Any]:
    """name -> dial-0 World from draw 0 of each of the first 20 random n_cal = 50 fits."""
    from gymlab.calibrate.model import world_params
    from gymlab.worlds.sampler import make_world

    c = _context()
    spec0 = c["spec"]
    out: dict[str, Any] = {}
    folder = OUT / f"v{version}"
    for i in range(N_WORLDS):
        key = f"n50_random_{i:02d}"
        rec = json.loads((folder / f"{key}.json").read_text(encoding="utf-8"))
        if not rec["accepted"]:
            continue
        ch = rec["selection"]["changes"]
        spec = spec0.with_structure(matching=tuple(tuple(p) for p in ch["matching"]),
                                    product_inhibition=ch["product_inhibition"],
                                    off_cycle=ch["off_cycle"], template=ch["template"])  # fmt: skip
        post = np.load(folder / f"{key}_posterior.npz")
        draw = {k: post[k][0] for k in post.files}
        wp = world_params(spec, draw)
        wp = replace(wp, noise=replace(wp.noise, p_fail=0.0))
        out[f"world_{key}"] = make_world(c["cfg"], wp, c["enc"], draw_index=0, seed=20261125 + i)
    return out


def landscapes(version: int) -> dict[str, np.ndarray]:
    """name -> measured yields over the grid (row order of the grid file)."""
    from gymlab.worlds.measurement import OK

    grid = _context()["grid"]
    out = {"real": grid["yield"].to_numpy(dtype=float)}
    for name, world in sampled_worlds(version).items():
        obs = world.measure(grid[DESIGN], round_index=0)
        out[name] = np.where(obs.status == OK, obs.value, 0.0)
    return out


def _features() -> np.ndarray:
    from gymlab.baselines.gp import gp_features

    c = _context()
    return gp_features(c["grid"], c["e_all"].z, COMPONENTS, CONDITIONS)[0].x


def _one(args: tuple[str, np.ndarray, np.ndarray, int, str]) -> dict[str, Any]:
    from gymlab.baselines.gpei import gp_ei, random_search

    name, x, y, seed, gp_model = args
    g, r = gp_ei(x, y, seed, model=gp_model), random_search(y, seed)
    return {"landscape": name, "seed": seed, "gp_ei": g.experiments, "gp_ei_reached": g.reached,
            "gp_fit_failures": g.fit_failures, "random": r.experiments,
            "random_reached": r.reached}  # fmt: skip


def runs_file(version: int, gp_model: str) -> Path:
    """legacy: the run of D-064; default: BoTorch's standard GP (D-073), kept apart."""
    name = "m9_runs.jsonl" if gp_model == "legacy" else f"m9_runs_{gp_model}.jsonl"
    return OUT / f"v{version}" / name


def edbo_published() -> tuple[float, int, int, int]:
    """EDBO's published GP-EI runs: median experiments to reach 90% of the grid maximum, runs
    that reach it, runs, and experiments per run."""
    from gymlab.validate.reference import gp_ei_long

    bo = gp_ei_long()
    goal = 0.9 * float(_context()["grid"]["yield"].max())
    hits = bo[bo["best_so_far"] >= goal].groupby("run")["experiment"].min()
    n_runs = bo["run"].nunique()
    effort = [float(hits.get(r, np.nan)) for r in range(n_runs)]
    per_run = int(bo.groupby("run")["experiment"].max().min())
    return float(np.nanmedian(effort)), int(np.sum(np.isfinite(effort))), n_runs, per_run


def run(version: int, workers: int, gp_model: str = "legacy") -> Path:
    from gymlab.validate.protocol import CONFIG as SHIELDS
    from gymlab.validate.protocol import check_version

    check_version(SHIELDS, version)  # records and configuration must agree (D-052)
    path = runs_file(version, gp_model)
    done = set()
    if path.exists():
        done = {(r["landscape"], r["seed"]) for r in map(json.loads, path.read_text().splitlines())}
    x = _features()
    lands = landscapes(version)
    todo = [(n, x, y, s, gp_model) for n, y in lands.items() for s in range(SEEDS)
            if (n, s) not in done]  # fmt: skip
    print(f"{len(done)} done, {len(todo)} to run", flush=True)
    with open(path, "a", encoding="utf-8") as fh:
        for task, rec, error in run_tasks(_one, todo, workers, max_tasks_per_child=None):
            if error is not None:  # not recorded, so a rerun retries it (D-059)
                print(f"{task[0]} seed {task[3]}: ERROR {short_error(error)}\n{error}", flush=True)
                continue
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
    return path


def summarise(version: int, gp_model: str = "legacy") -> str:
    folder = OUT / f"v{version}"
    recs = [json.loads(x) for x in runs_file(version, gp_model).read_text().splitlines()]
    real = [r for r in recs if r["landscape"] == "real"]
    worlds = [r for r in recs if r["landscape"] != "real"]
    med = {s: (float(np.median([r[s] for r in real])), float(np.median([r[s] for r in worlds])))
           for s in ("gp_ei", "random")}  # fmt: skip
    order_real = med["gp_ei"][0] < med["random"][0]
    order_world = med["gp_ei"][1] < med["random"][1]
    ratios = {s: med[s][1] / med[s][0] for s in med}
    ok = order_real == order_world and all(0.5 <= v <= 1.5 for v in ratios.values())
    per_world: dict[str, list[float]] = {}
    for r in worlds:
        per_world.setdefault(r["landscape"], []).append(r["gp_ei"])
    edbo, n_hit, n_runs, per_run = edbo_published()
    lines = [
        "## M9: optimiser behaviour",
        "",
        f"GP-EI (BoTorch qLogEI, batch 5) and random search, {SEEDS} seeds each; experiments "
        "to reach 90% of the landscape maximum (cap 300; a run that never reaches it counts "
        "as 305).",
        "",
        "| Strategy | Real grid (median) | Sampled worlds (median, pooled) | World / real |",
        "| --- | --- | --- | --- |",
    ]
    lines += [f"| {s} | {med[s][0]:.0f} | {med[s][1]:.0f} | {ratios[s]:.2f} |" for s in med]
    lines += [
        "",
        f"- Worlds: {len(per_world)}; median GP-EI effort per world ranges "
        f"{min(np.median(v) for v in per_world.values()):.0f}–"
        f"{max(np.median(v) for v in per_world.values()):.0f}.",
        f"- Ordering (GP-EI faster than random): real {order_real}, worlds {order_world}.",
        f"- EDBO's published GP-EI runs (batch 5): median {edbo:.0f} experiments to 90% of the "
        f"grid maximum ({n_hit} of {n_runs} runs reach it within their {per_run} experiments).",
        f"- **M9 pass (same ordering; ratios within 0.5–1.5): {'yes' if ok else 'no'}.**",
        "",
    ]
    text = "\n".join(lines)
    if gp_model != "legacy":  # the validation report keeps the run it was written from
        text = text.replace(
            "## M9: optimiser behaviour", f"## M9 with GP-EI model '{gp_model}' (D-073)"
        )
    (folder / ("m9.md" if gp_model == "legacy" else f"m9_{gp_model}.md")).write_text(
        text, encoding="utf-8"
    )
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.validate.m9")
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--summarise-only", action="store_true")
    parser.add_argument(
        "--gp-ei",
        choices=("legacy", "default"),
        default="legacy",
        help="legacy: D-064's GP; default: BoTorch's standard GP (D-073)",
    )
    args = parser.parse_args(argv)
    if not args.summarise_only:
        run(args.version, args.workers, args.gp_ei)
    print(summarise(args.version, args.gp_ei))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
