"""Standardised descriptors of a configuration's levels (Sections 4.3 and 5.2).

Each component level maps to catalogue entries (for Shields: tables/shields_levels_v0.csv).
Each declared descriptor is standardised with the catalogue-wide median and IQR. The result
is the z matrix the rate constants read: one row per level, one column per ``factor.descriptor``.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import pandas as pd

from gymlab.config.schema import ChemistryConfig
from gymlab.descriptors.catalogue import TABLES, load_catalogue
from gymlab.descriptors.scaling import Scale, read_scaling, standardise

ROOT = Path(__file__).resolve().parents[2]
# kraken-derived (D-021): git-ignored; the website keeps it on its data volume (D-070)
PHOSPHINES = Path(
    os.environ.get("GYMLAB_PHOSPHINES")
    or ROOT / "data" / "processed" / "descriptors" / "phosphines_v0.csv"
)
# the table `python -m gymlab.descriptors.build` writes from the pinned kraken archive (data card)
PHOSPHINES_SHA256 = "50f7f09dfa1288c1ce345a58df13e9c724685e4aad87693cf7d4bb3bff10b41c"
# every catalogue version's table, line endings normalised: v1 from `build_v1` (D-075,
# docs/descriptor_catalogue_v1.md). The website installs only these (D-070, D-077).
PHOSPHINES_SHA256_BY_VERSION = {
    "v0": PHOSPHINES_SHA256,
    "v1": "f0029c5de0b7c868e4de555d34a25ba8077f3728e4264ca15c5483450fa73400",
}


def table_sha256(data: bytes) -> str:
    """SHA-256 of a text table, line endings normalised (Windows and Linux builds agree)."""
    import hashlib

    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def phosphine_path(version: str) -> Path:
    """The kraken-derived table of a catalogue version: v0 (``PHOSPHINES``), or
    ``phosphines_<version>.csv`` beside it (v1: principal-component representatives, D-075)."""
    if version == "v0":
        return PHOSPHINES
    return PHOSPHINES.with_name(f"phosphines_{version}.csv")


def phosphine_table(version: str = "v0") -> pd.DataFrame:
    """The kraken-derived phosphine table (entry -> smiles and descriptors)."""
    return _class_values("phosphine", version)


def _class_values(cls: str, version: str) -> pd.DataFrame:
    if cls == "phosphine":
        path = phosphine_path(version)
        if not path.exists():
            builder = "build" if version == "v0" else f"build_{version}"
            raise FileNotFoundError(f"{path} missing: run python -m gymlab.descriptors.{builder}")
        return pd.read_csv(path, index_col=0)
    table = load_catalogue(version).wide(cls)
    if cls == "anion":
        computed = pd.read_csv(TABLES / f"computed_{version}.csv").set_index("entry")["value"]
        table["anion_volume"] = computed
    return table


def level_descriptors(
    config: ChemistryConfig, levels_file: Path | None = None
) -> dict[str, pd.DataFrame]:
    """For each component factor: a (levels × descriptors) frame of z-scores, in level order."""
    version = config.catalogue
    levels_file = levels_file or TABLES / f"{config.chemistry.split('_')[0]}_levels_{version}.csv"
    with open(levels_file, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    scaling: dict[str, dict[str, Scale]] = read_scaling(TABLES / f"scaling_{version}.json")
    out: dict[str, pd.DataFrame] = {}
    cache: dict[str, pd.DataFrame] = {}
    for fname, factor in config.factors.items():
        if factor.role != "component" or not factor.descriptors:
            continue
        levels = factor.levels
        if not isinstance(levels, list):
            raise ValueError(f"{fname}: level names are needed to look up descriptors")
        frame = pd.DataFrame(index=[str(level) for level in levels], columns=factor.descriptors,
                             dtype=float)  # fmt: skip
        for level in frame.index:
            entries = [r for r in rows if r["factor"] == fname and r["level"] == level]
            if not entries:
                raise ValueError(f"{fname}={level!r} is not mapped to the catalogue")
            for d in factor.descriptors:
                hits = []
                for r in entries:
                    if r["class"] not in cache:
                        cache[r["class"]] = _class_values(r["class"], version)
                    table = cache[r["class"]]
                    if d in table.columns and d in scaling.get(r["class"], {}):
                        column = table[d].to_numpy(dtype=float)
                        value = float(column[table.index.get_loc(r["entry"])])
                        hits.append(standardise(value, scaling[r["class"]][d]))
                if len(hits) != 1:
                    raise ValueError(f"{fname}={level!r}: descriptor {d!r} found {len(hits)} times")
                frame.loc[level, d] = hits[0]
        out[fname] = frame
    return out
