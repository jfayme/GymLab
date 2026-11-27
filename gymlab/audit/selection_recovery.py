"""Does structure selection keep a real gate at 50 points, and reject a false one? (D-057)

    uv run python -m gymlab.audit.selection_recovery run --worlds 12 --workers 6
    uv run python -m gymlab.audit.selection_recovery report

The second half of the gate-discovery test. The first half (``audit/gate_recovery.py``, D-053)
asked whether the activity-cliff screen *nominates* a planted gate. This study runs the whole
selection that a validation subsample runs: the screen inside every fold, the candidate fits,
and the Section 6.5 rule (Δelpd ≥ 4 and ≥ 2 SE). It asks whether the rule then *keeps* it.

For each world, prior parameters of the chemistry's current model version are drawn, and:

- **gated arm**: a clear cliff is planted on a screenable descriptor (width < 0.25 z, changing
  at least 20% of the pool's active status, by rejection sampling: the case the screen finds);
- **null arm**: the same world and the same 50 random designs without it.

The designs are measured with the world's noise, detection limit and failed runs. To isolate the
gate question and keep the cost down, the other structure candidates (product inhibition, the
off-cycle reservoir, matching) are switched off; ``--all-candidates`` keeps them. Prior worlds
only: no real outcome is read. Results are resumable, one JSON line per world and arm.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from gymlab.parallel import run_tasks, short_error

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "processed" / "selection_recovery"
SEED = 20261127
N_CAL = 50
CLEAR_WIDTH = 0.25
CLEAR_VISIBLE = 0.2
TRIES = 500


def gate_only(config: Any) -> Any:
    """The configuration with every structure candidate but the screened gates switched off."""
    from gymlab.config.loader import read_yaml
    from gymlab.config.schema import ChemistryConfig

    raw = read_yaml(ROOT / "configs" / "chemistry" / f"{config.chemistry}.yaml")
    raw["modules"]["product_inhibition"] = "off"
    if isinstance(raw["modules"].get("off_cycle"), dict):
        raw["modules"]["off_cycle"]["mode"] = "off"
    else:
        raw["modules"]["off_cycle"] = "off"
    for key in ("activation", "deactivation_2nd"):
        if key in raw["modules"]:
            raw["modules"][key] = "off"
    if "pairwise_matching" in raw.get("operators", {}):
        raw["operators"]["pairwise_matching"]["mode"] = "off"
    return ChemistryConfig.model_validate(raw)


def plant_clear_gate(cfg: Any, enc: Any, designs: Any, params: Any, rng: np.random.Generator,
                     priors: Any, y_cut: float) -> tuple[Any, float]:  # fmt: skip
    """A gate that is a clear cliff in this world (rejection sampling), and its visibility."""
    from gymlab.audit.gate_recovery import screenable
    from gymlab.worlds.params import GateParams
    from gymlab.worlds.sampler import make_world
    from gymlab.worlds.truth import truth

    pool = enc.encode(designs)
    cols = screenable(enc, pool)
    names = pool.descriptor_names
    offset, w_sd = priors.gate_width
    base = truth(make_world(cfg, params, enc, draw_index=-1, seed=0), designs) >= y_cut
    for _ in range(TRIES):
        m = int(rng.choice(cols))
        levels = np.unique(pool.z[:, m])
        gate = GateParams(names[m], float(rng.uniform(levels[1], levels[-2])),
                          float(offset + abs(rng.normal(0.0, w_sd))),
                          float(rng.choice([-1.0, 1.0])), ("cat",))  # fmt: skip
        if gate.width >= CLEAR_WIDTH:
            continue
        world = make_world(cfg, replace(params, gate=gate), enc, draw_index=-1, seed=0)
        visible = float(np.mean((truth(world, designs) >= y_cut) != base))
        if visible >= CLEAR_VISIBLE:
            return gate, visible
    raise RuntimeError("no clear cliff found in this world; try another seed")


def run_world(i: int, arm: str, chemistry: str, seed: int, all_candidates: bool) -> dict[str, Any]:
    from gymlab.audit.gate_recovery import _observed
    from gymlab.calibrate.guard import DataGuard
    from gymlab.calibrate.model import model_spec
    from gymlab.calibrate.priors import load_priors
    from gymlab.calibrate.select import active_cut, select
    from gymlab.config import load_config
    from gymlab.worlds.design import candidate_pool
    from gymlab.worlds.sampler import default_encoder, make_world, sample_prior_params

    cfg = load_config(ROOT / "configs" / "chemistry" / f"{chemistry}.yaml")
    fit_cfg = cfg if all_candidates else gate_only(cfg)
    priors = load_priors(cfg.chemistry)
    enc = default_encoder(cfg)
    designs = candidate_pool(cfg)
    rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
    params = replace(sample_prior_params(cfg, enc, seed + i, priors), gate=None, extra_gates=())
    try:
        gate, visible = plant_clear_gate(
            cfg, enc, designs, params, rng, priors, active_cut(cfg, priors)
        )
    except RuntimeError as e:  # a world with no clear cliff on offer: record it, do not stop
        return {"world": i, "arm": arm, "chemistry": chemistry, "version": cfg.version,
                "skipped": str(e), "seconds": 0.0}  # fmt: skip
    rows = np.sort(rng.choice(len(designs), N_CAL, replace=False))
    p = replace(params, gate=gate) if arm == "gated" else params
    y = _observed(make_world(cfg, p, enc, draw_index=-1, seed=seed + i), designs.iloc[rows], 0)
    keep = np.isfinite(y)  # failed runs are dropped, as from real data
    cal = [int(r) for r in rows[keep]]
    others = sorted(set(range(len(designs))) - set(cal))
    guard = DataGuard.build(f"selection_recovery_{chemistry}_{i}_{arm}", calibration=cal,
                            validation=others)  # fmt: skip
    spec = model_spec(fit_cfg, enc, priors)
    start = time.perf_counter()
    sel = select(fit_cfg, spec, priors, guard, cal, enc.encode(designs.iloc[cal]), y[keep],
                 seed=seed + 1000 * i + (0 if arm == "gated" else 500))  # fmt: skip
    kept = [(g[0], float(g[1])) for g in sel.spec.extra_gates]
    nominated = [c.candidate for c in sel.comparisons if c.candidate.startswith("gate:")]
    return {
        "world": i, "arm": arm, "chemistry": chemistry, "version": cfg.version,
        "planted": {"descriptor": gate.descriptor, "sign": gate.sign, "theta": gate.theta,
                    "width": gate.width, "visible": visible},
        "n_cal": len(cal), "nominated": nominated, "kept_gates": kept,
        "kept_planted": (gate.descriptor, gate.sign) in kept,
        "structure": sel.spec.structure_label, "method": sel.method,
        "base_accepted": sel.diagnostics.accepted,
        "comparisons": [c.__dict__ for c in sel.comparisons],
        "seconds": time.perf_counter() - start, "all_candidates": all_candidates,
    }  # fmt: skip


def results_path(chemistry: str, version: int) -> Path:
    return OUT / f"{chemistry}_v{version}.jsonl"


def _worker(args: tuple[int, str, str, int, bool]) -> str:
    return json.dumps(run_world(*args), default=float)


def run(chemistry: str, worlds: int, workers: int, seed: int, all_candidates: bool) -> Path:
    from gymlab.config import load_config

    version = load_config(ROOT / "configs" / "chemistry" / f"{chemistry}.yaml").version
    OUT.mkdir(parents=True, exist_ok=True)
    path = results_path(chemistry, version)
    done = set()
    if path.exists():
        done = {
            (r["world"], r["arm"]) for r in map(json.loads, path.read_text("utf-8").splitlines())
        }
    todo = [(i, arm, chemistry, seed, all_candidates) for i in range(worlds)
            for arm in ("gated", "null") if (i, arm) not in done]  # fmt: skip
    print(f"{len(done)} done, {len(todo)} to run with {workers} workers", flush=True)
    for task, line, error in run_tasks(_worker, todo, workers):
        if error is not None:  # not recorded, so a rerun retries it
            print(f"world {task[0]} {task[1]}: ERROR {short_error(error)}\n{error}", flush=True)
            continue
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(describe(json.loads(line)), flush=True)
    return path


def describe(r: dict[str, Any]) -> str:
    """One progress line for a record, skipped or fitted."""
    what = f"skipped ({r['skipped']})" if r.get("skipped") else f"kept {r['kept_gates']}"
    return f"world {r['world']} {r['arm']}: {what} ({r['seconds']:.0f} s)"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a share k / n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    # clamped: at k = 0 or n rounding leaves a bound a hair outside [0, 1] ("-0%")
    return max(0.0, float(centre - half)), min(1.0, float(centre + half))


def summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    skipped = [r for r in records if r.get("skipped")]
    records = [r for r in records if not r.get("skipped")]
    gated = [r for r in records if r["arm"] == "gated"]
    null = [r for r in records if r["arm"] == "null"]
    # selection screens only after the base fit passes its checks (calibrate/select.py), so
    # the screen's share is over those worlds; "kept" stays over all, as validation would see it
    screened = [r for r in gated if r["base_accepted"]]

    def share(rs: list[dict[str, Any]], key: Any) -> float:
        return float(np.mean([key(r) for r in rs])) if rs else float("nan")

    def planted_label(r: dict[str, Any]) -> str:
        return f"gate:{r['planted']['descriptor']}{'+' if r['planted']['sign'] > 0 else '-'}"

    nominated = [r for r in screened if planted_label(r) in r["nominated"]]
    deltas = [c["delta"] for r in gated for c in r["comparisons"]
              if c["candidate"] == planted_label(r)]  # fmt: skip
    return {
        "n_gated": len(gated), "n_null": len(null), "n_screened": len(screened),
        "nominated": share(screened, lambda r: r in nominated),
        "n_nominated": len(nominated),
        "kept_if_nominated": share(nominated, lambda r: r["kept_planted"]),
        "kept": share(gated, lambda r: r["kept_planted"]),
        "false_kept": share(null, lambda r: bool(r["kept_gates"])),
        "base_accepted": share(records, lambda r: r["base_accepted"]),
        "kfold": share(records, lambda r: r["method"] == "kfold"),
        "delta_median": float(np.median(deltas)) if deltas else float("nan"),
        "hours": sum(r["seconds"] for r in records) / 3600.0,
        "kept_ci": wilson(sum(r["kept_planted"] for r in gated), len(gated)),
        "false_ci": wilson(sum(bool(r["kept_gates"]) for r in null), len(null)),
        "skipped": len(skipped),
    }  # fmt: skip


def report(chemistry: str, version: int) -> str:
    path = results_path(chemistry, version)
    records = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    s = summary(records)

    def pct(x: float) -> str:
        return "—" if not np.isfinite(x) else f"{100 * x:.0f}%"

    text = "\n".join(
        [
            f"# Selection recovery of a planted gate: {chemistry}, model version {version} (D-057)",
            "",
            f"Generated by `uv run python -m gymlab.audit.selection_recovery report`; do not "
            f"edit by "
            f"hand. Prior worlds only: no real outcome was read. {s['n_gated']} worlds with a "
            f"planted clear cliff (width < {CLEAR_WIDTH} z, changing ≥ {100 * CLEAR_VISIBLE:.0f}% "
            f"of designs) and the same {s['n_null']} worlds without it; {N_CAL} random designs "
            "each; the full selection of a validation subsample (screen in every fold, Section 6.5 "
            "rule).",
            "",
            "| Measure | Result |",
            "| --- | --- |",
            f"| The screen nominated the planted gate | {pct(s['nominated'])} of the "
            f"{s['n_screened']} gated worlds whose base fit passed (the screen runs only then) |",
            f"| The elpd rule kept it, when nominated | {pct(s['kept_if_nominated'])} of "
            f"{s['n_nominated']} |",
            f"| **The elpd rule kept it** | **{pct(s['kept'])}** of gated worlds (95% interval "
            f"{pct(s['kept_ci'][0])}–{pct(s['kept_ci'][1])}) |",
            f"| A gate was kept in a world without one | {pct(s['false_kept'])} of null worlds "
            f"(95% interval {pct(s['false_ci'][0])}–{pct(s['false_ci'][1])}) |",
            f"| Worlds skipped (no clear cliff on offer) | {s['skipped']} |",
            f"| Median Δelpd of the planted gate's candidate | {s['delta_median']:.1f} |",
            f"| Base fits accepted | {pct(s['base_accepted'])} |",
            f"| Comparisons by 10-fold cross-validation | {pct(s['kfold'])} |",
            f"| Compute | {s['hours']:.1f} worker-hours |",
            "",
            "Reading: if the rule rarely keeps a clear cliff at 50 points, version 2's validation "
            "will mostly score the base model, and gates matter only for the reference fit and for "
            "larger calibration sets.",
            "",
        ]
    )
    out = ROOT / "reports" / f"phase1_selection_recovery_{chemistry}.md"
    out.write_text(text, encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.audit.selection_recovery")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", default="shields_direct_arylation")
    r.add_argument("--worlds", type=int, default=12)
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--seed", type=int, default=SEED)
    r.add_argument("--all-candidates", action="store_true")
    rep = sub.add_parser("report")
    rep.add_argument("--config", default="shields_direct_arylation")
    rep.add_argument("--after-pid", type=int, default=None,
                     help="wait for this run process to end first (D-060)")  # fmt: skip
    args = parser.parse_args(argv)
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    if args.command == "run":
        run(args.config, args.worlds, args.workers, args.seed, args.all_candidates)
    else:
        from gymlab.config import load_config
        from gymlab.validate.queue_after import alive

        while args.after_pid is not None and alive(args.after_pid):
            time.sleep(60)

        v = load_config(ROOT / "configs" / "chemistry" / f"{args.config}.yaml").version
        print(report(args.config, v))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
