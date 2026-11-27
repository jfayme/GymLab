"""Export the results the website charts, as small committed JSON files (run locally).

    uv run python -m gymlab.web.export_results

The website has no access to data/processed (git-ignored fits and posteriors). This writes
reports/data/validation_v1.json (per subsample: design, size, acceptance, selected structure and
the metrics of the grey box and both GPs) and reports/data/sbc_shields.json (per parameter: rank
histogram, uniformity p, recovery and contraction). Both are derived results; no measured yield
is included.
"""

from __future__ import annotations

import json
from pathlib import Path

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


def main() -> int:
    print(export_validation())
    print(export_sbc())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
