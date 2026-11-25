"""Catalogue-wide standardisation (EXECUTION_PLAN.md, Section 4.3).

z = (x − median) / IQR over all entries of a class in a catalogue version, never over a
dataset, so a coefficient means the same thing in every chemistry (R17). The statistics are
stored with the catalogue version and with every world.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

MIN_ENTRIES = 8  # below this a class's median and IQR are too unstable to define a scale


@dataclass(frozen=True)
class Scale:
    median: float
    iqr: float
    n: int
    q25: float
    q75: float


def class_scaling(table: pd.DataFrame, descriptors: list[str]) -> dict[str, Scale]:
    """Median and IQR (numpy linear-interpolation quantiles) per numeric descriptor."""
    scales = {}
    for d in descriptors:
        x = pd.to_numeric(table[d], errors="coerce").dropna().to_numpy(dtype=float)
        if len(x) < MIN_ENTRIES:
            raise ValueError(f"{d}: only {len(x)} values; at least {MIN_ENTRIES} are needed")
        q25, med, q75 = (float(v) for v in np.quantile(x, [0.25, 0.5, 0.75]))
        if not q75 > q25:
            raise ValueError(f"{d}: interquartile range is zero")
        scales[d] = Scale(median=med, iqr=q75 - q25, n=len(x), q25=q25, q75=q75)
    return scales


def standardise(value: float, scale: Scale) -> float:
    return (value - scale.median) / scale.iqr


def write_scaling(path: Path, version: str, scaling: dict[str, dict[str, Scale]]) -> None:
    payload = {
        "catalogue_version": version,
        "definition": "z = (x - median) / (q75 - q25); numpy.quantile, linear interpolation",
        "classes": {
            cls: {d: asdict(s) for d, s in sorted(scales.items())}
            for cls, scales in sorted(scaling.items())
        },
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def read_scaling(path: Path) -> dict[str, dict[str, Scale]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        cls: {d: Scale(**s) for d, s in scales.items()}
        for cls, scales in payload["classes"].items()
    }
