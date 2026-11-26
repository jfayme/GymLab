"""Measured grids for validation, by configuration (P1.7; P1.11).

``load_grid(config)`` returns one row per measured design: a column per factor (named as in
the configuration) and ``yield``. Dispatch:

- ``shields_direct_arylation``: data.shields.load_grid (the 1,728-point grid);
- a configuration whose ``data`` is an Olympus dataset folder (``data/raw/olympus/<name>``):
  ``data.csv`` has no header, and its columns are the parameters of ``config.json`` in order,
  then the measurements. Factor names in the configuration must equal Olympus's parameter
  names, and categorical levels its option strings, so no mapping table can drift.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from gymlab.config import ChemistryConfig

ROOT = Path(__file__).resolve().parents[2]


def olympus_columns(folder: Path) -> tuple[list[str], list[str]]:
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    params = [p["name"] for p in cfg["parameters"]]
    outs = [m["name"] for m in cfg.get("measurements", cfg.get("objectives", []))]
    return params, outs


def load_olympus(folder: Path, observable: str = "yield") -> pd.DataFrame:
    params, outs = olympus_columns(folder)
    df = pd.read_csv(folder / "data.csv", header=None, names=[*params, *outs])
    if observable not in outs:
        raise ValueError(f"{folder.name}: no measurement {observable!r} (has {outs})")
    out = df[params].copy()
    out["yield"] = df[observable].astype(float)
    return out.reset_index(drop=True)


def load_grid(config: ChemistryConfig) -> pd.DataFrame:
    if config.chemistry == "shields_direct_arylation":
        from gymlab.data.shields import load_grid as shields

        return shields()
    if config.data and "olympus" in Path(config.data).parts:
        grid = load_olympus(ROOT / config.data, (config.observables or ["yield"])[0])
        missing = set(config.factors) - set(grid.columns)
        if missing:
            raise ValueError(f"{config.chemistry}: factors {sorted(missing)} not in the data")
        for name, f in config.factors.items():
            if f.role == "component" and isinstance(f.levels, list):
                extra = set(grid[name].astype(str)) - set(map(str, f.levels))
                if extra:
                    raise ValueError(
                        f"{config.chemistry}.{name}: unlisted levels {sorted(extra)[:3]}"
                    )
        return grid
    raise ValueError(f"{config.chemistry}: no grid loader for data {config.data!r}")
