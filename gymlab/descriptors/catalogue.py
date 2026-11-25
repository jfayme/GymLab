"""Universal descriptor catalogue (EXECUTION_PLAN.md, Section 4).

The catalogue is organised by component class. Tabulated classes live in
``tables/catalogue_<version>.yaml``; every value resolves to a source with a citation. The
phosphine class is built from kraken (``phosphine_table``), and the kraken-derived table is
not committed (docs/decisions.md, D-021).
"""

from __future__ import annotations

import datetime
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from gymlab.config.loader import read_yaml

TABLES = Path(__file__).resolve().parent / "tables"
VERSION = "v0"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Source(_Strict):
    citation: str = Field(min_length=10)
    url: str | None
    retrieved: datetime.date | None
    secondary: bool = False


class DescriptorSpec(_Strict):
    unit: str
    meaning: str
    source: str | None = None


class Value(_Strict):
    value: float | str | None
    source: str | None = None
    note: str | None = None


class Entry(_Strict):
    name: str
    smiles: str | None
    values: dict[str, Value]


class ComponentClass(_Strict):
    description: str
    descriptors: dict[str, DescriptorSpec]
    entries: dict[str, Entry]


class Catalogue(_Strict):
    version: str
    sources: dict[str, Source]
    classes: dict[str, ComponentClass]

    @model_validator(mode="after")
    def _every_value_has_a_source(self) -> Catalogue:
        for cname, cls in self.classes.items():
            for d, spec in cls.descriptors.items():
                if spec.source is not None and spec.source not in self.sources:
                    raise ValueError(f"{cname}.{d}: unknown source {spec.source!r}")
            for ename, entry in cls.entries.items():
                for d, val in entry.values.items():
                    if d not in cls.descriptors:
                        raise ValueError(f"{cname}.{ename}: undeclared descriptor {d!r}")
                    src = val.source or cls.descriptors[d].source
                    if val.value is not None and src is None:
                        raise ValueError(f"{cname}.{ename}.{d}: value without a source")
                    if src is not None and src not in self.sources:
                        raise ValueError(f"{cname}.{ename}.{d}: unknown source {src!r}")
                    if val.value is None and not val.note:
                        raise ValueError(f"{cname}.{ename}.{d}: a missing value needs a note")
        return self

    def source_of(self, cls: str, entry: str, descriptor: str) -> str:
        val = self.classes[cls].entries[entry].values[descriptor]
        src = val.source or self.classes[cls].descriptors[descriptor].source
        assert src is not None
        return src

    def wide(self, cls: str) -> pd.DataFrame:
        """Entries × descriptors (numeric where possible); missing values are NaN."""
        spec = self.classes[cls]
        rows = {}
        for ename, entry in spec.entries.items():
            row: dict[str, Any] = {"name": entry.name, "smiles": entry.smiles}
            for d in spec.descriptors:
                v = entry.values.get(d)
                row[d] = _numeric(v.value) if v is not None else math.nan
            rows[ename] = row
        return pd.DataFrame.from_dict(rows, orient="index")


def _numeric(value: float | str | None) -> Any:
    if value is None:
        return math.nan
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return float(value)


def _parse_values(raw: dict[str, Any], descriptors: set[str]) -> dict[str, Value]:
    values = {}
    for key, item in raw.items():
        if key in ("name", "smiles"):
            continue
        if key not in descriptors:
            raise ValueError(f"undeclared descriptor {key!r}")
        values[key] = Value(**item) if isinstance(item, dict) else Value(value=item)
    return values


def load_catalogue(version: str = VERSION, tables: Path = TABLES) -> Catalogue:
    raw = read_yaml(tables / f"catalogue_{version}.yaml")
    classes = {}
    for cname, craw in raw["classes"].items():
        descriptors = {k: DescriptorSpec(**v) for k, v in craw["descriptors"].items()}
        entries = {}
        for ename, eraw in craw["entries"].items():
            entries[ename] = Entry(
                name=str(eraw["name"]),
                smiles=eraw.get("smiles"),
                values=_parse_values(eraw, set(descriptors)),
            )
        classes[cname] = ComponentClass(
            description=str(craw["description"]).strip(), descriptors=descriptors, entries=entries
        )
    return Catalogue(version=str(raw["version"]), sources=raw["sources"], classes=classes)


# ---------------------------------------------------------------------------------------------
# Phosphines from kraken (DFT level, except the cone angle, which kraken gives at xTB level).


@dataclass(frozen=True)
class KrakenDescriptor:
    name: str
    column: str
    sheet: str
    scale: float
    unit: str
    meaning: str
    level: str


KRAKEN_SOURCE = (
    "Gensch, T. et al. J. Am. Chem. Soc. 144, 1205-1217 (2022), SI data archive "
    "ja1c09718_si_002.zip, descriptors.xlsx (docs/data_cards/kraken.md)"
)

PHOSPHINE_DESCRIPTORS: tuple[KrakenDescriptor, ...] = (
    KrakenDescriptor(
        "vbur_min",
        "vbur_vbur_min",
        "DFT_data",
        1 / 1.8,
        "%",
        "minimum %Vbur over conformers (SI p. 12: A^3 / 1.8)",
        "DFT conformers",
    ),
    KrakenDescriptor(
        "vbur_boltz",
        "vbur_vbur_boltz",
        "DFT_data",
        1 / 1.8,
        "%",
        "Boltzmann-averaged %Vbur",
        "DFT conformers",
    ),
    KrakenDescriptor(
        "sterimol_b1",
        "sterimol_B1_boltz",
        "DFT_data",
        1.0,
        "angstrom",
        "Sterimol B1, Boltzmann average",
        "DFT conformers",
    ),
    KrakenDescriptor(
        "sterimol_b5",
        "sterimol_B5_boltz",
        "DFT_data",
        1.0,
        "angstrom",
        "Sterimol B5, Boltzmann average",
        "DFT conformers",
    ),
    KrakenDescriptor(
        "sterimol_l",
        "sterimol_L_boltz",
        "DFT_data",
        1.0,
        "angstrom",
        "Sterimol L, Boltzmann average",
        "DFT conformers",
    ),
    KrakenDescriptor(
        "cone_angle",
        "cone_angle",
        "XTB_data_Ni",
        1.0,
        "degree",
        "exact ligand cone angle, Ni(CO)3 complexes, Boltzmann average (SI p. 15)",
        "GFN2-xTB conformers",
    ),
    KrakenDescriptor(
        "vmin",
        "vmin_vmin_boltz",
        "DFT_data",
        1.0,
        "hartree",
        "minimum electrostatic potential in the P lone-pair region",
        "PBE0-D3BJ",
    ),
    KrakenDescriptor(
        "homo",
        "fmo_e_homo_boltz",
        "DFT_data",
        1.0,
        "hartree",
        "HOMO energy, Boltzmann average",
        "PBE0-D3BJ",
    ),
    KrakenDescriptor(
        "nbo_p",
        "nbo_P_boltz",
        "DFT_data",
        1.0,
        "e",
        "NBO natural population (charge) on P",
        "PBE0-D3BJ",
    ),
)


def phosphine_table(descriptors_xlsx: Path) -> pd.DataFrame:
    """The phosphine class: one row per kraken DFT ligand (index ``kraken:<ID>``)."""
    dft = pd.read_excel(descriptors_xlsx, sheet_name="DFT_data")
    dft["ID"] = dft["ID"].astype(int)
    table = pd.DataFrame(index=dft["ID"])
    table["smiles"] = dft.set_index("ID")["smiles"]
    xtb_cache: dict[str, pd.DataFrame] = {}
    for d in PHOSPHINE_DESCRIPTORS:
        if d.sheet == "DFT_data":
            series = dft.set_index("ID")[d.column]
        else:
            if d.sheet not in xtb_cache:
                xtb_cache[d.sheet] = _xtb_boltzmann(descriptors_xlsx, d.sheet)
            series = xtb_cache[d.sheet][d.column]
        table[d.name] = pd.to_numeric(series, errors="coerce") * d.scale
    table.index = [f"kraken:{i}" for i in table.index]
    return table


def _xtb_boltzmann(path: Path, sheet: str) -> pd.DataFrame:
    """xTB sheets have a two-row header: statistic group, then property name."""
    raw = pd.read_excel(path, sheet_name=sheet, header=[0, 1])
    ids = raw.iloc[:, 0].astype(int)
    boltz = pd.DataFrame(raw.xs("boltzmann_averaged_data", axis=1, level=0))
    boltz.index = pd.Index(ids)
    return boltz
