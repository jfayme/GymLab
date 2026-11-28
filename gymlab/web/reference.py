"""Unmodified Shields experimental reference grid for the side-by-side 3D explorer.

Respects D-002 (third-party data never committed to Git):
- Locally (when ``data/raw/shields/experiment_index.csv`` is present), packs the 1,728 measured
  yields directly from ``gymlab.data.shields.load_grid()``.
- On Railway, serves the pinned JSON once installed on the persistent volume under
  ``$GYMLAB_DATA/reference/shields_real_grid.json`` via ``python -m gymlab.web.upload_shields``.
"""

from __future__ import annotations

import base64
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FILENAME = "shields_real_grid.json"
# Exact SHA-256 of canonical bytes produced by build_reference_bytes() from the pinned EDBO data.
SHIELDS_REFERENCE_SHA256 = "2aa80fa2913dfed0983b5dc9aa8bac60ceddee91f0b107cb3feae717d8d380a7"


def payload_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def reference_path(data_dir: Path) -> Path:
    return data_dir / "reference" / FILENAME


def build_reference_payload() -> dict[str, Any]:
    """Pack the 1,728 unmodified experimental Shields yields in candidate_pool order."""
    from gymlab.data.shields import load_grid
    from gymlab.episode.runner import config_and_pool
    from gymlab.worlds.design import component_levels, numeric_levels

    cfg, pool = config_and_pool("shields_direct_arylation")
    df = load_grid()
    cols = list(pool.columns)
    merged = pool.merge(df[[*cols, "yield"]], on=cols, how="left")
    if len(merged) != len(pool) or merged["yield"].isna().any():
        raise ValueError("Shields experimental grid does not match candidate_pool 1-to-1")

    y = merged["yield"].to_numpy(dtype=float)
    u = np.clip(np.round(y * 100.0), 0, 65535).astype("<u2")
    comp = component_levels(cfg)
    num = numeric_levels(cfg)
    factors: list[dict[str, Any]] = []
    shape: list[int] = []
    for f, levels in comp.items():
        factors.append({"name": f, "kind": "component", "unit": cfg.factors[f].unit,
                        "levels": list(levels)})  # fmt: skip
        shape.append(len(levels))
    for f, nlevels in num.items():
        factors.append({"name": f, "kind": "continuous", "unit": cfg.factors[f].unit,
                        "levels": [float(x) for x in nlevels]})  # fmt: skip
        shape.append(len(nlevels))

    best = int(np.argmax(y))
    return {
        "chemistry": cfg.chemistry,
        "experimental": True,
        "n_experiments": len(y),
        "source": "Shields et al., Nature 590, 89–96 (2021) — 1,728 unmodified experimental yields",
        "factors": factors,
        "shape": shape,
        "scale": 0.01,
        "yield_u16": base64.b64encode(u.tobytes()).decode("ascii"),
        "grid_max": round(float(np.max(y)), 2),
        "best": {
            **{
                c: (str(pool.iloc[best][c]) if c in comp else float(pool.iloc[best][c]))
                for c in cols
            },
            "yield": round(float(y[best]), 2),
        },
        "median": round(float(np.median(y)), 2),
        "inactive_share": round(float(np.mean(y < 10.0)), 4),
    }


@lru_cache(maxsize=1)
def build_reference_bytes() -> bytes:
    payload = build_reference_payload()
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")


def load_reference_bytes(data_dir: Path) -> bytes | None:
    """Load the packed Shields grid from the data volume, or build locally if raw data exist."""
    installed = reference_path(data_dir)
    if installed.exists():
        return installed.read_bytes()
    raw_csv = ROOT / "data" / "raw" / "shields" / "experiment_index.csv"
    if raw_csv.exists():
        return build_reference_bytes()
    return None
