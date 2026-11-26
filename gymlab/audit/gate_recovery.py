"""Can the activity-cliff screen find a gate from 50 points? (D-053)

    uv run python -m gymlab.audit.gate_recovery --worlds 100

A simulation study on prior worlds of one chemistry; no real outcome is read. For each world:

- draw parameters from the prior (version 2 has no gate of its own);
- **gated arm**: plant a gate on a descriptor the screen may use (a component with at least
  ``MIN_LEVELS`` levels), with a random direction, a threshold between the second-lowest and
  second-highest level values, and a width from the gate-width prior;
- **null arm**: the same world and the same rows, with no gate;
- measure 50 random designs with the world's own noise, detection limit and failed runs, and
  run the screen exactly as structure selection does.

Scored: **power**, the share of gated worlds in which the screen nominates the planted descriptor
with the planted direction; the error of its cut; and the **false-nomination rate**, the share
of null worlds in which it nominates any gate. Power is reported by two properties of the
planted gate. **Visibility**: the share of the candidate pool whose noise-free status (active at
10% yield or not) the gate changes, so a gate in a world that stays active everywhere counts as
invisible. **Sharpness**: the gate's width in z units; a wide gate lowers activity gradually,
which is a slope rather than a cliff. It lives in ``audit/`` because visibility needs the
worlds' noise-free yields (truth isolation, CLAUDE.md). This tests the screen alone.
Whether the elpd rule then keeps a true gate needs fits, and is a long run.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261126
N_CAL = 50
VISIBLE_BINS = (0.0, 0.05, 0.2, 0.5, 1.0001)
WIDTH_BINS = (0.0, 0.2, 0.4, 10.0)
CLIFF_WIDTH = 0.25  # z units: sharper than this, and ...
CLIFF_VISIBLE = 0.2  # ... changing at least this share of designs: a "clear cliff"


@dataclass(frozen=True)
class Trial:
    world: int
    descriptor: str
    sign: float
    theta: float
    width: float
    strength: float  # share of the pool switched off by the planted gate (activity < 0.5)
    visible: float  # share of the pool whose noise-free active status the gate changes
    found: bool  # the planted descriptor and direction are among the nominations
    found_first: bool  # ... and ranked first
    cut_error: float  # |cut - theta| in z units when found, else NaN
    null_nominated: bool  # the null arm nominated any gate


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-x)))


def screenable(enc: Any, pool: Any) -> list[int]:
    """Columns the screen may use on the full pool (components with enough levels)."""
    from gymlab.calibrate.threshold_screen import MIN_LEVELS

    cols = []
    for m, ref in enumerate(pool.descriptor_names):
        comp = ref.split(".")[0]
        if comp in pool.component_names:
            lv = pool.level_index[:, pool.component_names.index(comp)]
            if len(np.unique(lv)) >= MIN_LEVELS:
                cols.append(m)
    return cols


def _observed(world: Any, designs: Any, round_index: int) -> np.ndarray:
    from gymlab.worlds.measurement import FAILED, LOD

    obs = world.measure(designs, round_index=round_index)
    y = np.where(obs.status == LOD, 0.0, obs.value)
    return np.where(obs.status == FAILED, np.nan, y)


def run(chemistry: str, worlds: int, seed: int, permutations: int = 500,
        encoder: Any = None) -> list[Trial]:  # fmt: skip
    from gymlab.calibrate.priors import load_priors
    from gymlab.calibrate.select import active_cut
    from gymlab.calibrate.threshold_screen import screen
    from gymlab.config import load_config
    from gymlab.worlds.design import candidate_pool
    from gymlab.worlds.params import GateParams
    from gymlab.worlds.sampler import default_encoder, make_world, sample_prior_params
    from gymlab.worlds.truth import truth

    cfg = load_config(ROOT / "configs" / "chemistry" / f"{chemistry}.yaml")
    priors = load_priors(cfg.chemistry)
    enc = encoder or default_encoder(cfg)
    designs = candidate_pool(cfg)
    pool = enc.encode(designs)
    cols = screenable(enc, pool)
    if not cols:
        raise ValueError(f"{chemistry}: no component has enough levels for the screen")
    from gymlab.calibrate.priors import detection_limit

    lod = detection_limit(cfg, priors.raw)
    y_cut = active_cut(cfg, priors)
    offset, w_sd = priors.gate_width
    names = pool.descriptor_names
    out = []
    for i in range(worlds):
        rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
        params = sample_prior_params(cfg, enc, seed + i, priors)
        params = replace(params, gate=None, extra_gates=())
        m = int(rng.choice(cols))
        levels = np.unique(pool.z[:, m])
        theta = float(rng.uniform(levels[1], levels[-2]))
        width = float(offset + abs(rng.normal(0.0, w_sd)))
        sign = float(rng.choice([-1.0, 1.0]))
        gate = GateParams(names[m], theta, width, sign, ("cat",))
        strength = float(np.mean(_sigmoid(sign * (pool.z[:, m] - theta) / width) < 0.5))
        rows = rng.choice(len(designs), N_CAL, replace=False)
        sub = designs.iloc[rows]
        e = enc.encode(sub)
        results, status = [], []
        for arm, p in (("gated", replace(params, gate=gate)), ("null", params)):
            world = make_world(cfg, p, enc, draw_index=-1, seed=seed + i)
            status.append(truth(world, designs) >= y_cut)
            y = _observed(world, sub, round_index=0 if arm == "gated" else 1)
            ok = np.isfinite(y)
            noms = screen(e.z[ok], names, e.level_index[ok], e.component_names, y[ok], lod,
                          seed + i, y_cut, permutations)  # fmt: skip
            results.append(noms)
        hits = [n for n in results[0] if n.descriptor == names[m] and n.sign == sign]
        out.append(Trial(
            world=i, descriptor=names[m], sign=sign, theta=theta, width=width,
            strength=strength, visible=float(np.mean(status[0] != status[1])),
            found=bool(hits),
            found_first=bool(results[0]) and results[0][0] in hits,
            cut_error=abs(hits[0].cut - theta) if hits else float("nan"),
            null_nominated=bool(results[1]),
        ))  # fmt: skip
    return out


def _power(trials: list[Trial], sel: np.ndarray) -> float:
    picked = [t.found for t, k in zip(trials, sel, strict=True) if k]
    return float(np.mean(picked)) if picked else float("nan")


def summary(trials: list[Trial]) -> dict[str, Any]:
    vis = np.array([t.visible for t in trials])
    wid = np.array([t.width for t in trials])
    errors = np.array([t.cut_error for t in trials if t.found])
    clear = (wid < CLIFF_WIDTH) & (vis >= CLIFF_VISIBLE)

    def by(values: np.ndarray, edges: tuple[float, ...]) -> list[dict[str, Any]]:
        out = []
        for lo, hi in pairwise(edges):
            sel = (values >= lo) & (values < hi)
            out.append({"low": lo, "high": hi, "n": int(sel.sum()), "power": _power(trials, sel)})
        return out

    return {
        "n": len(trials),
        "power": float(np.mean([t.found for t in trials])),
        "power_first": float(np.mean([t.found_first for t in trials])),
        "clear_n": int(clear.sum()),
        "power_clear": _power(trials, clear),
        "cut_error_median": float(np.median(errors)) if errors.size else float("nan"),
        "false_nomination": float(np.mean([t.null_nominated for t in trials])),
        "by_visible": by(vis, VISIBLE_BINS),
        "by_width": by(wid, WIDTH_BINS),
    }


def report(trials: list[Trial], chemistry: str, seed: int, permutations: int) -> str:
    s = summary(trials)

    def pct(x: float) -> str:
        return "—" if not np.isfinite(x) else f"{100 * x:.0f}%"

    lines = [
        f"# Gate recovery by the activity-cliff screen: {chemistry} (D-053)",
        "",
        f"Generated by `uv run python -m gymlab.audit.gate_recovery --config {chemistry} "
        f"--worlds {s['n']} --seed {seed}`; do not edit by hand. Prior worlds only: no real "
        f"outcome was read. {N_CAL} random designs per world, measured with the world's noise, "
        f"detection limit and failed runs; screen with {permutations} permutations.",
        "",
        "| Measure | Result |",
        "| --- | --- |",
        f"| Power, all planted gates: descriptor and direction nominated | {pct(s['power'])} "
        f"of {s['n']} |",
        f"| Power, clear cliffs (width < {CLIFF_WIDTH:g} z, changing at least "
        f"{100 * CLIFF_VISIBLE:g}% of designs) | {pct(s['power_clear'])} of {s['clear_n']} |",
        f"| Planted gate ranked first | {pct(s['power_first'])} of {s['n']} |",
        f"| Median distance of the cut from θ, when found | {s['cut_error_median']:.2f} z |",
        f"| False nomination: any gate in the same world without one | "
        f"{pct(s['false_nomination'])} of {s['n']} (the permutation test's level is 5%) |",
        "",
        "Power by visibility (share of designs whose noise-free active status the gate changes):",
        "",
        "| Visibility | Worlds | Power |",
        "| --- | --- | --- |",
    ]
    for b in s["by_visible"]:
        lines.append(
            f"| {100 * b['low']:.0f}–{100 * min(b['high'], 1.0):.0f}% | {b['n']} "
            f"| {pct(b['power'])} |"
        )
    lines += ["", "Power by sharpness (gate width, z units):", "",
              "| Width | Worlds | Power |", "| --- | --- | --- |"]  # fmt: skip
    for b in s["by_width"]:
        span = f"{b['low']:g} and wider" if b["high"] > 5 else f"{b['low']:g}–{b['high']:g}"
        lines.append(f"| {span} | {b['n']} | {pct(b['power'])} |")
    lines += [
        "",
        "Reading the cut: the screen places its cut where the measured yields change, which can "
        "lie away from θ. In an active world a gate must cut turnover several-fold before yields "
        "fall below 10%. The gate's θ prior is centred on the cut with sd 0.5 z, so the fit can "
        "move it.",
        "",
        "Null worlds keep the prior's per-ligand random effects, which can mimic a cliff, so a "
        "nomination there counts as false here; the elpd rule would still have to keep it. "
        "Whether that rule keeps true gates and rejects false ones needs fits: a separate, long "
        "run.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.audit.gate_recovery")
    parser.add_argument("--config", default="shields_direct_arylation")
    parser.add_argument("--worlds", type=int, default=100)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--permutations", type=int, default=500)
    args = parser.parse_args(argv)
    trials = run(args.config, args.worlds, args.seed, args.permutations)
    text = report(trials, args.config, args.seed, args.permutations)
    path = ROOT / "reports" / f"phase1_gate_recovery_{args.config}.md"
    path.write_text(text, encoding="utf-8")
    import sys

    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
