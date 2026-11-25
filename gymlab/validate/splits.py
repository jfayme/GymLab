"""Fixed data splits drawn at the start (EXECUTION_PLAN.md, Section 6.6).

The HypBO test tier is "a stratified 10% of BB set aside at the start". BB is one
sequential campaign (43 batches of 16 in run order; random first batch, then optimised
batches) that also holds baseline-control rows. The strata are therefore campaign fifth ×
row type (control or search). They need no outcome values, so drawing the split reads no
H₂ data (docs/decisions.md, D-026).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "data" / "splits"
HYPBO_SEED = 20261125
TEST_FRACTION = 0.10
COMPONENTS = [
    "AcidRed871_0gL", "L-Cysteine-100gL", "MethyleneB_250mgL", "NaCl-3M", "NaOH-1M",
    "P10-MIX1", "PVP-1wt", "RhodamineB1_0gL", "SDS-1wt", "Sodiumsilicate-1wt",
]  # fmt: skip


def is_control(inputs: pd.DataFrame, tol: float = 0.05) -> pd.Series:
    """Baseline controls: only P10 and L-cysteine present (Burger et al., PDF p. 3)."""
    others = [c for c in COMPONENTS if c not in ("P10-MIX1", "L-Cysteine-100gL")]
    return (inputs[others].abs() <= tol).all(axis=1)


def hypbo_bb_test_split(inputs: pd.DataFrame, seed: int = HYPBO_SEED) -> list[int]:
    """Row positions of the BB test tier. Takes ``inputs`` only (component amounts)."""
    if "Target" in inputs.columns:
        raise ValueError("the split must be drawn from inputs only")
    n = len(inputs)
    fifth = np.minimum((np.arange(n) * 5) // n, 4)
    control = is_control(inputs).to_numpy()
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    for f in range(5):
        for c in (False, True):
            members = np.flatnonzero((fifth == f) & (control == c))
            k = round(TEST_FRACTION * len(members))
            chosen += sorted(int(i) for i in rng.choice(members, size=k, replace=False))
    return sorted(chosen)


def write_split(path: Path, name: str, rows: list[int], n_total: int, note: str) -> None:
    payload = {"name": name, "n_total": n_total, "n_test": len(rows), "seed": HYPBO_SEED,
               "note": note, "test_rows": rows}  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def read_split(path: Path) -> list[int]:
    return [int(i) for i in json.loads(path.read_text(encoding="utf-8"))["test_rows"]]
