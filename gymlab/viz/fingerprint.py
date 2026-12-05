"""Landscape fingerprint (EXECUTION_PLAN.md, Section 10 and Appendix D; M10).

The same functions run on the real Shields grid (measured yields, Phase 1 validation) and on
worlds, so dial-0 worlds can be compared with real data.

- **Candidate graph:** designs are nodes; two designs are neighbours if they differ in one
  categorical level or one continuous grid step.
- **Local optimum:** a design strictly better than all its neighbours. **Basin:** the designs
  whose steepest-ascent path ends at that optimum. Reported: the count of optima and the
  global basin's share of the pool.
- **Interaction share:** the variance share of two-factor and higher terms in an ANOVA of
  logit-transformed yield, p = (y + 0.5)/101 (offset 0.5%).
- **Correlation length:** λ = −1 / ln ρ(1), ρ(1) the lag-1 autocorrelation of yield along
  random walks on the graph (seeded).
- **Fitness–distance correlation:** Spearman between yield and graph distance to the global
  optimum.
- **Mechanistic share** (worlds only): R² of ln(y + 0.5) of the full world explained by the
  same world with its residual effects removed.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

CLIFF = 30.0  # yield points between neighbouring designs (D-047); m10 passes 30% of the range
WALKS = 200
WALK_LENGTH = 100
WALK_SEED = 20261125


@dataclass(frozen=True)
class Graph:
    neighbours: list[np.ndarray]


def candidate_graph(designs: pd.DataFrame, categorical: list[str], ordered: list[str]) -> Graph:
    """Neighbours: one categorical factor changed to any other level, or one ordered factor moved
    to an adjacent level, all other factors equal."""
    cols = categorical + ordered
    codes = {}
    for c in cols:
        levels = sorted(designs[c].unique())
        codes[c] = designs[c].map({v: i for i, v in enumerate(levels)}).to_numpy()
    key = {tuple(int(codes[c][i]) for c in cols): i for i in range(len(designs))}
    sizes = {c: int(codes[c].max()) + 1 for c in cols}
    out = []
    for i in range(len(designs)):
        here = [int(codes[c][i]) for c in cols]
        nb = []
        for j, c in enumerate(cols):
            steps = (range(sizes[c]) if c in categorical
                     else [here[j] - 1, here[j] + 1])  # fmt: skip
            for v in steps:
                if v == here[j] or not 0 <= v < sizes[c]:
                    continue
                other = here.copy()
                other[j] = v
                k = key.get(tuple(other))
                if k is not None:
                    nb.append(k)
        out.append(np.asarray(sorted(nb), dtype=int))
    return Graph(out)


def local_optima(y: np.ndarray, g: Graph) -> np.ndarray:
    return np.asarray([i for i, nb in enumerate(g.neighbours) if np.all(y[i] > y[nb])], dtype=int)


def basins(y: np.ndarray, g: Graph) -> np.ndarray:
    """For each design, the optimum its steepest-ascent path ends at (−1 if it ends on a
    plateau that is not a strict optimum)."""
    end = np.full(len(y), -2, dtype=int)
    optima = set(local_optima(y, g).tolist())
    for start in range(len(y)):
        path, i = [], start
        while end[i] == -2:
            path.append(i)
            nb = g.neighbours[i]
            j = int(nb[np.argmax(y[nb])]) if nb.size else i
            if y[j] <= y[i]:
                end[i] = i if i in optima else -1
                break
            i = j
        for p in path:
            end[p] = end[i]
    return end


def interaction_share(designs: pd.DataFrame, y: np.ndarray, factors: list[str]) -> float:
    """1 − (main-effect sum of squares)/(total), logit scale; exact for a balanced factorial."""
    p = (np.asarray(y, float) + 0.5) / 101.0
    t = np.log(p / (1.0 - p))
    total = float(np.sum((t - t.mean()) ** 2))
    main = 0.0
    for f in factors:
        means = pd.Series(t).groupby(designs[f].to_numpy()).transform("mean").to_numpy()
        main += float(np.sum((means - t.mean()) ** 2))
    return 1.0 - main / total


def correlation_length(y: np.ndarray, g: Graph, seed: int = WALK_SEED) -> float:
    rng = np.random.default_rng(seed)
    a, b = [], []
    for _ in range(WALKS):
        i = int(rng.integers(len(y)))
        for _ in range(WALK_LENGTH):
            j = int(rng.choice(g.neighbours[i]))
            a.append(y[i])
            b.append(y[j])
            i = j
    rho = float(np.corrcoef(a, b)[0, 1])
    return float(-1.0 / np.log(rho)) if 0.0 < rho < 1.0 else float("nan")


def graph_distance(g: Graph, source: int) -> np.ndarray:
    dist = np.full(len(g.neighbours), -1, dtype=int)
    dist[source] = 0
    queue = deque([source])
    while queue:
        i = queue.popleft()
        for j in g.neighbours[i]:
            if dist[j] < 0:
                dist[j] = dist[i] + 1
                queue.append(int(j))
    return dist


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation with average tie ranks (matches scipy.stats.spearmanr)."""
    rx = pd.Series(x).rank(method="average").to_numpy(dtype=np.float64)
    ry = pd.Series(y).rank(method="average").to_numpy(dtype=np.float64)
    if np.std(rx) == 0.0 or np.std(ry) == 0.0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def fingerprint(designs: pd.DataFrame, y: np.ndarray, categorical: list[str],
                ordered: list[str], g: Graph | None = None,
                jump: float = CLIFF) -> dict[str, float]:  # fmt: skip
    g = g or candidate_graph(designs, categorical, ordered)
    y = np.asarray(y, float)
    opt = local_optima(y, g)
    best = int(opt[np.argmax(y[opt])]) if opt.size else int(np.argmax(y))
    ends = basins(y, g)
    dist = graph_distance(g, best)
    return {
        "local_optima": int(opt.size),
        "global_basin_share": float(np.mean(ends == best)),
        "interaction_share": interaction_share(designs, y, categorical + ordered),
        "correlation_length": correlation_length(y, g),
        "fitness_distance_corr": _spearman(y, dist),
        "cliff_share": cliff_share(y, g, jump),
    }


def cliff_share(y: np.ndarray, g: Graph, jump: float = CLIFF) -> float:
    """Share of neighbouring design pairs (one change apart) whose yields differ by at least
    ``jump``: how often one step in the design space falls off an activity cliff."""
    diffs = [abs(y[i] - y[j]) for i, nb in enumerate(g.neighbours) for j in nb if j > i]
    return float(np.mean(np.asarray(diffs) >= jump)) if diffs else float("nan")


def yield_mechanistic_share(y_full: np.ndarray, y_mech: np.ndarray) -> float:
    a, b = np.log(np.asarray(y_full) + 0.5), np.log(np.asarray(y_mech) + 0.5)
    return float(1.0 - np.var(a - b) / np.var(a))


# ---- M10: dial-0 worlds against the real grid (Phase 1 validation) -------------------------


def m10(version: int) -> str:
    """Fingerprints of the real grid (measured) and of the 20 sampled dial-0 worlds (measured
    once, as M9's lookups, and noise-free), with the GP-EI effort from M9's runs."""
    import json
    from dataclasses import replace

    from gymlab.validate.m9 import landscapes, sampled_worlds
    from gymlab.validate.protocol import COMPONENTS, CONDITIONS, DESIGN, OUT, _context
    from gymlab.worlds.truth import truth

    c = _context()
    grid = c["grid"]
    designs = grid[DESIGN]
    CATEGORICAL, ORDERED = COMPONENTS, CONDITIONS  # from the configuration (D-056)
    jump = c["cfg"].measurement.fraction(0.30) - c["cfg"].measurement.fraction(0.0)
    g = candidate_graph(designs, CATEGORICAL, ORDERED)
    lands = landscapes(version)
    worlds = sampled_worlds(version)
    folder = OUT / f"v{version}"
    effort: dict[str, list[float]] = {}
    runs = folder / "m9_runs.jsonl"
    if runs.exists():
        for r in map(json.loads, runs.read_text(encoding="utf-8").splitlines()):
            effort.setdefault(r["landscape"], []).append(r["gp_ei"])
    rows = []
    for name, y in lands.items():
        fp = fingerprint(designs, y, CATEGORICAL, ORDERED, g, jump)
        fp["gp_ei_effort"] = float(np.median(effort[name])) if name in effort else float("nan")
        if name in worlds:
            w = worlds[name]
            clean = truth(w, designs)
            mech = truth(replace(w, params=replace(w.params, level_effects={}, pair_effects={})),
                         designs)  # fmt: skip
            fp["mechanistic_share"] = yield_mechanistic_share(clean, mech)
            nf = fingerprint(designs, clean, CATEGORICAL, ORDERED, g, jump)
            fp.update({f"{k}_noise_free": v for k, v in nf.items()})
        rows.append((name, fp))
    keys = ["local_optima", "global_basin_share", "interaction_share", "correlation_length",
            "fitness_distance_corr", "cliff_share", "gp_ei_effort"]  # fmt: skip
    real = dict(rows[0][1])
    wl = [fp for name, fp in rows if name != "real"]
    lines = [
        "## M10: landscape fingerprint (Appendix D)",
        "",
        f"Real grid: measured yields. Worlds: {len(wl)} sampled dial-0 worlds, draw 0 of each "
        "accepted fit among the first 20 random n_cal = 50 subsamples (rejected fits are not "
        "used), measured once (as the real grid is) and, in the last column, noise-free. No "
        "pass level is agreed yet (R18); reported for version 0.1.",
        "",
        "| Statistic | Real grid | Worlds, measured (median; 10–90%) "
        "| Worlds, noise-free (median) |",
        "| --- | --- | --- | --- |",
    ]
    for k in keys:
        v = np.array([fp[k] for fp in wl], dtype=float)
        nfree = np.array([fp.get(f"{k}_noise_free", np.nan) for fp in wl], dtype=float)
        lines.append(f"| {k} | {real[k]:.3g} | {np.nanmedian(v):.3g} "
                     f"({np.nanquantile(v, 0.1):.3g}–{np.nanquantile(v, 0.9):.3g}) | "
                     f"{np.nanmedian(nfree):.3g} |")  # fmt: skip
    ms = [fp["mechanistic_share"] for fp in wl if "mechanistic_share" in fp]
    lines += [
        "",
        "- Mechanistic share of the worlds (ln yield explained without residual effects): "
        f"median {np.median(ms):.2f} (range {min(ms):.2f}–{max(ms):.2f}).",
        "",
    ]
    text = "\n".join(lines)
    (folder / "m10.md").write_text(text, encoding="utf-8")
    return text


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="python -m gymlab.viz.fingerprint")
    parser.add_argument("--version", type=int, required=True)
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    print(m10(args.version))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
