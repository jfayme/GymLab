"""Does each dial make optimisation harder? A preview of P3.5 (Section 9.5; D-068).

    uv run python -m gymlab.audit.dial_ranges run --workers 14
    uv run python -m gymlab.audit.dial_ranges report

For every dial at 0, 0.25, 0.5, 0.75 and 1 (0 is shared), on prior worlds of the catalysis
chemistry, GP-EI and random search (20 seeds each) look for 90% of the world's true best yield.
GP-EI reads each batch in its own round (D-073: round offsets, drift and process noise act
between batches; before, one round served every design); success is judged on the true
yield, so lucky noise is not rewarded. Section 9.5
keeps the range where GP-EI beats random search by a clear margin; its third strategy, the
correct-structure agent, comes in Phase 4, so this is a preview with two of the three.

Prior worlds only: no real outcome is read. Results are resumable, one JSON line per task.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from gymlab.parallel import run_tasks, short_error

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "processed" / "dial_ranges"
REPORT = ROOT / "reports" / "phase3_dial_ranges_preview.md"
WORLDS = tuple(range(1, 9))
VALUES = (0.25, 0.5, 0.75, 1.0)
SEEDS = 20


def settings() -> list[tuple[str, float]]:
    from gymlab.worlds.dials import KNOWN

    return [("none", 0.0)] + [(d, v) for d in KNOWN for v in VALUES]


@lru_cache(maxsize=8)  # a worker runs many seeds on the same world: build it once
def landscape(seed: int, dial: str, value: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(features, one measured round, truth) of a prior world over the candidate pool. The
    measured round is kept for the near-best shares; the searches read round by round."""
    from gymlab.baselines.gp import gp_features
    from gymlab.config import load_config
    from gymlab.worlds.design import candidate_pool
    from gymlab.worlds.measurement import OK
    from gymlab.worlds.sampler import default_encoder, make_world, sample_prior_params
    from gymlab.worlds.truth import truth

    cfg = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")
    enc = default_encoder(cfg)
    pool = candidate_pool(cfg)
    dials = {dial: value} if value else {}
    w = make_world(cfg, sample_prior_params(cfg, enc, seed), enc, draw_index=-1, seed=seed,
                   dials=dials)  # fmt: skip
    obs = w.measure(pool, round_index=0)
    seen = np.where(obs.status == OK, obs.value, 0.0)  # failed and < LOD runs read as nothing
    comps = [f for f, x in cfg.factors.items() if x.role == "component"]
    conds = [f for f, x in cfg.factors.items() if x.role != "component"]
    x = gp_features(pool, enc.encode(pool).z, comps, conds)[0].x
    return x, seen, truth(w, pool)


@lru_cache(maxsize=8)
def built(seed: int, dial: str, value: float) -> tuple[Any, Any]:
    """The world and its candidate pool (for reading batches round by round)."""
    from gymlab.config import load_config
    from gymlab.worlds.design import candidate_pool
    from gymlab.worlds.sampler import default_encoder, make_world, sample_prior_params

    cfg = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")
    enc = default_encoder(cfg)
    dials = {dial: value} if value else {}
    w = make_world(cfg, sample_prior_params(cfg, enc, seed), enc, draw_index=-1, seed=seed,
                   dials=dials)  # fmt: skip
    return w, candidate_pool(cfg)


def run_one(task: tuple[int, str, float, int]) -> dict[str, Any]:
    from gymlab.baselines.gpei import gp_ei, random_search
    from gymlab.worlds.measurement import OK

    world, dial, value, seed = task
    x, seen, true = landscape(world, dial, value)
    w, pool = built(world, dial, value)

    def observe(rows: list[int], round_index: int) -> np.ndarray:
        obs = w.measure(pool.iloc[rows], round_index=round_index)
        return np.where(obs.status == OK, obs.value, 0.0)

    g = gp_ei(x, None, seed, truth=true, observe=observe)
    r = random_search(seen, seed, truth=true)
    return {"world": world, "dial": dial, "value": value, "seed": seed,
            "gp_ei": g.experiments, "gp_ei_reached": g.reached,
            "random": r.experiments, "random_reached": r.reached}  # fmt: skip


def path() -> Path:
    return OUT / "runs.jsonl"


def tops_path() -> Path:
    return OUT / "tops.jsonl"


def top_one(task: tuple[int, str, float]) -> dict[str, Any]:
    """The near-best share of a world: how much of the pool is within 90% of the true best.
    The larger it is, the sooner any strategy, random included, lands in it."""
    from gymlab.baselines.gpei import TARGET

    world, dial, value = task
    true = landscape(world, dial, value)[2]
    return {"world": world, "dial": dial, "value": value,
            "near_best": float(np.mean(true >= TARGET * true.max()))}  # fmt: skip


def _done(file: Path, keys: tuple[str, ...]) -> set[tuple[Any, ...]]:
    if not file.exists():
        return set()
    rows = [json.loads(x) for x in file.read_text(encoding="utf-8").splitlines()]
    return {tuple(r[k] for k in keys) for r in rows}


def run(workers: int) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    tops = _done(tops_path(), ("world", "dial", "value"))
    todo_tops = [(w, d, v) for d, v in settings() for w in WORLDS if (w, d, v) not in tops]
    with tops_path().open("a", encoding="utf-8") as fh:
        for task, rec, error in run_tasks(top_one, todo_tops, workers, max_tasks_per_child=None):
            if error is not None:
                print(f"{task}: ERROR {short_error(error)}", flush=True)
                continue
            fh.write(json.dumps(rec) + "\n")
    done = _done(path(), ("world", "dial", "value", "seed"))
    todo = [(w, d, v, s) for d, v in settings() for w in WORLDS for s in range(SEEDS)
            if (w, d, v, s) not in done]  # fmt: skip
    print(f"{len(done)} done, {len(todo)} to run with {workers} workers", flush=True)
    with path().open("a", encoding="utf-8") as fh:
        # workers are reused: importing torch, BoTorch and JAX costs more than one task
        for task, rec, error in run_tasks(run_one, todo, workers, max_tasks_per_child=None):
            if error is not None:  # not recorded, so a rerun retries it
                print(f"{task}: ERROR {short_error(error)}", flush=True)
                continue
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
    return path()


def report() -> str:
    recs = [json.loads(x) for x in path().read_text(encoding="utf-8").splitlines()]
    by: dict[tuple[str, float], list[dict[str, Any]]] = {}
    for r in recs:
        by.setdefault((r["dial"], r["value"]), []).append(r)
    base = by.get(("none", 0.0), [])

    def med(rs: list[dict[str, Any]], k: str) -> float:
        return float(np.median([r[k] for r in rs])) if rs else float("nan")

    def fail(rs: list[dict[str, Any]], k: str) -> float:
        return float(np.mean([not r[f"{k}_reached"] for r in rs])) if rs else float("nan")

    lines = [
        "# Dial ranges, preview of P3.5 (Section 9.5; D-068)",
        "",
        "Generated by `uv run python -m gymlab.audit.dial_ranges report`; do not edit by hand. "
        f"Prior worlds of the catalysis chemistry ({len(WORLDS)}), 20 seeds per strategy. "
        "Experiments to reach 90% of the world's true best (budget 300; a run that never gets "
        "there counts as 305). Observations: one measured round; success: the true yield. "
        "Section 9.5's third strategy, the correct-structure agent, arrives in Phase 4.",
        "",
        "| Dial | Value | GP-EI (median) | Random (median) | Random / GP-EI | GP-EI never | "
        "Random never |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        f"| none | 0 | {med(base, 'gp_ei'):.0f} | {med(base, 'random'):.0f} | "
        f"{med(base, 'random') / med(base, 'gp_ei'):.2f} | {fail(base, 'gp_ei'):.0%} | "
        f"{fail(base, 'random'):.0%} |",
    ]
    from gymlab.worlds.dials import KNOWN

    for d in KNOWN:
        for v in VALUES:
            rs = by.get((d, v), [])
            if not rs:
                lines.append(f"| {d} | {v:g} | not run | | | | |")
                continue
            g, r = med(rs, "gp_ei"), med(rs, "random")
            lines.append(f"| {d} | {v:g} | {g:.0f} | {r:.0f} | {r / g:.2f} | "
                         f"{fail(rs, 'gp_ei'):.0%} | {fail(rs, 'random'):.0%} |")  # fmt: skip
    lines += ["", "Reading: a dial makes optimisation harder where GP-EI's median rises above "
              "the dial-0 row; it still discriminates between strategies where random / GP-EI "
              "stays clearly above 1. Pooled medians are dominated by worlds whose near-best "
              "region is large (any strategy lands in it within one batch), so the tables below "
              "show each world.", ""]  # fmt: skip
    lines += per_world(recs)
    text = "\n".join(lines)
    REPORT.write_text(text, encoding="utf-8")
    return text


def per_world(recs: list[dict[str, Any]]) -> list[str]:
    """Median experiments per world (GP-EI / random) and each world's near-best share."""
    by: dict[tuple[str, float, int], list[dict[str, Any]]] = {}
    for r in recs:
        by.setdefault((r["dial"], r["value"], r["world"]), []).append(r)
    share: dict[tuple[str, float, int], float] = {}
    if tops_path().exists():
        for x in tops_path().read_text(encoding="utf-8").splitlines():
            t = json.loads(x)
            share[(t["dial"], t["value"], t["world"])] = t["near_best"]
    head = "| Dial | Value | " + " | ".join(f"World {w}" for w in WORLDS) + " |"
    rule = "| --- | --- | " + " | ".join("---" for _ in WORLDS) + " |"
    out = ["## Each world: median experiments, GP-EI / random", "", head, rule]
    for d, v in settings():
        cells = []
        for w in WORLDS:
            rs = by.get((d, v, w), [])
            if not rs:
                cells.append("not run")
                continue
            g, r = np.median([x["gp_ei"] for x in rs]), np.median([x["random"] for x in rs])
            cells.append(f"{g:.0f} / {r:.0f}")
        out.append(f"| {d} | {v:g} | " + " | ".join(cells) + " |")
    if share:
        out += ["", "## Each world: near-best share (pool within 90% of the true best)", "",
                head, rule]  # fmt: skip
        for d, v in settings():
            cells = [f"{share[(d, v, w)]:.1%}" if (d, v, w) in share else "—" for w in WORLDS]
            out.append(f"| {d} | {v:g} | " + " | ".join(cells) + " |")
        out += ["", "With a near-best share p, random search needs about ln 2 / p draws for an "
                "even chance; a share above about 13% is reached within the first batch of five "
                "more often than not.", ""]  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.audit.dial_ranges")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=14)
    sub.add_parser("report")
    args = parser.parse_args(argv)
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    if args.command == "run":
        run(args.workers)
    else:
        print(report())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
