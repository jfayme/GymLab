"""Export the results the website charts, as small committed JSON files (run locally).

    uv run python -m gymlab.web.export_results

The website has no access to data/processed (git-ignored fits and posteriors). This writes
reports/data/validation_v1.json (per subsample: design, size, acceptance, selected structure and
the metrics of the grey box and both GPs) and reports/data/sbc_shields.json (per parameter: rank
histogram, uniformity p, recovery and contraction). Both are derived results; no measured yield
is included. reports/data/real_grid_v2.json holds the real Shields grid's landscape statistics
(the explorer's core-world comparison, D-069): shares, fingerprint and the M9 search efforts,
again no yields.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "data"
METRICS = (
    "M1_spearman",
    "M2_top5_recall",
    "M3_best_percentile",
    "M3_best_in_top5",
    "M4_mae",
    "M5_coverage90",
    "M6_deadzone_auc",
    "M7a_all",
    "M7b_all",
)


def current_version() -> int:
    from gymlab.config import load_config

    return load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml").version


def export_validation(version: int | None = None) -> Path:
    version = current_version() if version is None else version
    folder = ROOT / "data" / "processed" / "validation" / f"v{version}"
    rows = []
    for p in sorted(folder.glob("n*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        row = {
            "key": r["key"],
            "n_cal": r["n_cal"],
            "design": r["key"].split("_")[1],
            "accepted": r["accepted"],
            "structure": r["selection"]["structure"],
            "mechanistic_share": r.get("mechanistic_share"),
        }
        for model in ("grey", "gp_descriptors", "gp_onehot"):
            if model in r:
                row[model] = {k: r[model][k] for k in METRICS if k in r[model]}
        rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"validation_v{version}.json"
    path.write_text(
        json.dumps({"version": version, "subsamples": rows}, indent=1), encoding="utf-8"
    )
    return path


def export_sbc() -> Path:
    from gymlab.calibrate.sbc import results_path
    from gymlab.calibrate.sbc_report import summarise

    src = results_path("shields_direct_arylation", 50)  # the current model version's SBC
    recs = [json.loads(x) for x in src.read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = summarise(recs)
    payload = {"version": current_version(), "n": len(recs),
               "accepted": sum(r["accepted"] for r in recs), "parameters": rows}  # fmt: skip
    path = OUT / "sbc_shields.json"
    path.write_text(json.dumps(payload, indent=1, default=float), encoding="utf-8")
    return path


def export_real_grid(version: int | None = None) -> Path:
    """The real grid's statistics, as viz.core computes them for a world. Landscape statistics
    on real data are allowed after Phase 1 validation (M10 computes the same fingerprint)."""
    import numpy as np

    from gymlab.validate.m9 import edbo_published
    from gymlab.validate.protocol import COMPONENTS, CONDITIONS, DESIGN, _context
    from gymlab.validate.protocol import OUT as VOUT
    from gymlab.viz.core import random_median, shares
    from gymlab.viz.fingerprint import CLIFF, fingerprint

    version = current_version() if version is None else version
    c = _context()
    grid = c["grid"]
    y = grid["yield"].to_numpy(dtype=float)
    out: dict[str, Any] = shares(y, 100.0)
    out["best_yield"] = float(y.max())
    out["random_median"] = random_median(len(y), int(out["near_best_count"]))
    out["fingerprint"] = fingerprint(grid[DESIGN], y, COMPONENTS, CONDITIONS, None, CLIFF)
    runs = VOUT / f"v{version}" / "m9_runs.jsonl"
    real = [json.loads(x) for x in runs.read_text(encoding="utf-8").splitlines()]
    real = [r for r in real if r["landscape"] == "real"]
    out["m9"] = {"gp_ei_median": float(np.median([r["gp_ei"] for r in real])),
                 "random_median": float(np.median([r["random"] for r in real])),
                 "seeds": len(real), "edbo_published_gp_ei": edbo_published()[0]}  # fmt: skip
    out["source"] = (f"Shields et al. grid, 1,728 measured yields; M9 runs of version {version} "
                     "(50 seeds); EDBO's published GP-EI runs")  # fmt: skip
    path = OUT / f"real_grid_v{version}.json"
    path.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return path


def main() -> int:
    print(export_validation())
    print(export_sbc())
    print(export_real_grid())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
