"""Designs and their encoding for the kinetic model (Sections 5.2 and 8.1).

A design is one row of factor values: level names for components, numbers for amounts and
conditions. The candidate pool is the full grid of allowed levels. The encoder turns designs
into what the rate constants read: standardised descriptors z (catalogue-wide scaling), the
concentration, the temperature and the level index of every component.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from gymlab.config.schema import ChemistryConfig


def component_levels(config: ChemistryConfig) -> dict[str, list[str]]:
    out = {}
    for name, f in config.factors.items():
        if f.role != "component":
            continue
        if isinstance(f.levels, list):
            out[name] = [str(x) for x in f.levels]
        else:
            out[name] = [f"{name}_{i + 1:02d}" for i in range(int(f.levels or 0))]
    return out


GEOMETRIC = ("time", "res_time", "catalyst_loading")  # range factors spaced geometrically
TIME_UNITS = {"h": 1.0, "min": 1.0 / 60.0, "s": 1.0 / 3600.0}
N_RANGE_LEVELS = 5


def numeric_levels(config: ChemistryConfig) -> dict[str, list[float]]:
    """Discrete levels of amounts and conditions; a range is split into 5 levels
    (geometric for time and loading, linear otherwise; docs/decisions.md, D-035)."""
    out = {}
    for name, f in config.factors.items():
        if f.role not in ("amount", "condition"):
            continue
        if isinstance(f.levels, list):
            out[name] = [float(x) for x in f.levels]
        elif f.range is not None:
            lo, hi = f.range
            if name in GEOMETRIC:
                grid = np.geomspace(lo, hi, N_RANGE_LEVELS)
            else:
                grid = np.linspace(lo, hi, N_RANGE_LEVELS)
            out[name] = [float(round(x, 6)) for x in grid]
        else:
            raise ValueError(f"{name}: needs levels or a range")
    return out


def candidate_pool(config: ChemistryConfig) -> pd.DataFrame:
    """Every combination of allowed levels, in a fixed order (components first)."""
    comp, num = component_levels(config), numeric_levels(config)
    names = [*comp, *num]
    grid = itertools.product(*(comp[n] for n in comp), *(num[n] for n in num))
    return pd.DataFrame(list(grid), columns=names)


@dataclass(frozen=True)
class Encoded:
    z: np.ndarray  # (D, M) standardised descriptors, columns = descriptor_names
    descriptor_names: tuple[str, ...]  # "factor.descriptor"
    level_index: np.ndarray  # (D, F) integer level per component factor
    component_names: tuple[str, ...]
    concentration: np.ndarray  # (D,); c_ref when the configuration has no concentration factor
    temperature: np.ndarray  # (D,) °C; t_ref when the configuration has no temperature factor
    time_h: np.ndarray | None = None  # (D,) when time is a factor
    loading_pct: np.ndarray | None = None  # (D,) catalyst loading, mol%, when it is a factor


@dataclass(frozen=True)
class DesignEncoder:
    """Encodes designs given z-score tables per component (factor -> levels × descriptors)."""

    config: ChemistryConfig
    z_tables: dict[str, pd.DataFrame]
    concentration_factor: str = "concentration"
    temperature_factor: str = "temperature"
    time_factor: str = "time"
    loading_factor: str = "catalyst_loading"
    c_ref: float = 0.1
    t_ref: float = 25.0  # °C, used when the configuration has no temperature factor

    @property
    def descriptor_names(self) -> tuple[str, ...]:
        return tuple(self.config.descriptor_refs())

    def encode(self, designs: pd.DataFrame) -> Encoded:
        comp = component_levels(self.config)
        cols, idx = [], []
        for fname, levels in comp.items():
            lookup = {level: i for i, level in enumerate(levels)}
            values = designs[fname].astype(str)
            unknown = set(values) - set(lookup)
            if unknown:
                raise ValueError(
                    f"{fname}: levels not allowed by the configuration {sorted(unknown)}"
                )
            idx.append(values.map(lookup).to_numpy())
        for ref in self.descriptor_names:
            fname, d = ref.split(".", 1)
            table = self.z_tables[fname]
            positions = table.index.get_indexer(pd.Index(designs[fname].astype(str)))
            cols.append(table[d].to_numpy(dtype=float)[positions])
        return Encoded(
            z=np.column_stack(cols) if cols else np.zeros((len(designs), 0)),
            descriptor_names=self.descriptor_names,
            level_index=np.column_stack(idx).astype(np.int64),
            component_names=tuple(comp),
            concentration=self._column(designs, self.concentration_factor, self.c_ref),
            temperature=self._column(designs, self.temperature_factor, self.t_ref),
            time_h=self._time(designs),
            loading_pct=self._optional(designs, self.loading_factor),
        )

    def _column(self, designs: pd.DataFrame, name: str, default: float) -> np.ndarray:
        if name in self.config.factors:
            return designs[name].to_numpy(dtype=float)
        return np.full(len(designs), default)

    def _time(self, designs: pd.DataFrame) -> np.ndarray | None:
        """Reaction time in hours: the ``time`` factor, or a flow ``res_time`` (Reizman cases),
        converted from the factor's unit."""
        for name in (self.time_factor, "res_time"):
            if name in self.config.factors:
                unit = self.config.factors[name].unit or "h"
                return designs[name].to_numpy(dtype=float) * TIME_UNITS[unit]
        return None

    def _optional(self, designs: pd.DataFrame, name: str) -> np.ndarray | None:
        return designs[name].to_numpy(dtype=float) if name in self.config.factors else None


def synthetic_z_tables(config: ChemistryConfig, seed: int) -> dict[str, pd.DataFrame]:
    """Seeded standard-normal descriptors for configurations without catalogue entries (toy)."""
    rng = np.random.default_rng(seed)
    out = {}
    for fname, levels in component_levels(config).items():
        descs = config.factors[fname].descriptors
        out[fname] = pd.DataFrame(rng.normal(size=(len(levels), len(descs))), index=levels,
                                  columns=descs)  # fmt: skip
    return out
