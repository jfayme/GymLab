"""HypBO's packaging of Burger et al. (2020): photocatalytic H₂ evolution (P2.2; Section 8.3).

    uv run python -m gymlab.data.hypbo

Builds ``data/processed/hypbo/her_bb.csv`` and ``her_sc.csv`` (git-ignored) from
``data/raw/hypbo/her_data_combined.csv`` (BB rows, then the SC workbook in the same order and
values; docs/data_cards/hypbo_her.md):

- columns renamed to the configuration's factor names (configs/chemistry/her_photocatalysis.yaml);
- ``batch``: BB (primary: calibration, validation and the fixed 10% test tier of
  ``data/splits/hypbo_bb_test.json``) or SC (a separate batch with its own offset);
- ``tier`` for BB rows: ``test`` for the fixed split, otherwise ``pool`` (calibration
  subsamples are drawn from the pool later, with a DataGuard);
- the SC row with a negative NaOH amount (combined-file index 679) is dropped (D-019);
- ``h2_umol``: the ``Target`` column, µmol H₂ in the 60 min photolysis.

``vial_concentrations`` converts dispensed amounts to concentrations in the constant 5 mL of
liquid (Burger et al. 2020, PDF p. 3): c = V × stock / 5 mL. Stocks are those the column labels
encode (data card; the L-cysteine stock is an open question, label value used). Molar masses
are computed from the structures (RDKit average molar mass), never typed in.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "hypbo"
OUT = ROOT / "data" / "processed" / "hypbo"
SPLIT = ROOT / "data" / "splits" / "hypbo_bb_test.json"
TOTAL_ML = 5.0
DROPPED_SC_INDEX = 679  # negative NaOH (D-019)

COLUMNS = {
    "P10-MIX1": "p10", "AcidRed871_0gL": "acid_red_87", "MethyleneB_250mgL": "methylene_blue",
    "RhodamineB1_0gL": "rhodamine_b", "L-Cysteine-100gL": "l_cysteine", "NaOH-1M": "naoh",
    "Sodiumsilicate-1wt": "sodium_silicate", "NaCl-3M": "nacl", "PVP-1wt": "pvp", "SDS-1wt": "sds",
}  # fmt: skip

# Stock solutions as the column labels encode them: (value, unit). "wt" stocks are taken as
# 10 g/L (1 wt% of a dilute aqueous solution, density 1.00 g/mL).
STOCKS = {
    "acid_red_87": (1.0, "g/L"), "methylene_blue": (0.25, "g/L"), "rhodamine_b": (1.0, "g/L"),
    "l_cysteine": (100.0, "g/L"), "naoh": (1.0, "M"), "sodium_silicate": (10.0, "g/L"),
    "nacl": (3.0, "M"), "pvp": (10.0, "g/L"), "sds": (10.0, "g/L"),
}  # fmt: skip

# Structures for molar masses (salts as dispensed; PubChem names in the comments).
SMILES = {
    "acid_red_87": "[Na+].[Na+].[O-]C(=O)c1ccccc1-c1c2cc(Br)c([O-])c(Br)c2oc2c(Br)c(=O)c(Br)cc12",
    # eosin Y disodium salt (Acid Red 87), C20H6Br4Na2O5
    "methylene_blue": "CN(C)c1ccc2nc3ccc(cc3[s+]c2c1)N(C)C.[Cl-]",  # methylene blue chloride
    "rhodamine_b": "CCN(CC)c1ccc2c(c1)[o+]c1cc(ccc1c2-c1ccccc1C(=O)O)N(CC)CC.[Cl-]",
    "l_cysteine": "N[C@@H](CS)C(=O)O",
    "sodium_silicate": "[Na+].[Na+].[O-][Si](=O)O[Si](=O)[O-]",  # sodium disilicate Na2Si2O5
    "sds": "CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]",
}


def molar_mass(component: str) -> float:
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    mol = Chem.MolFromSmiles(SMILES[component])
    if mol is None:
        raise ValueError(f"{component}: unparsable SMILES")
    return float(Descriptors.MolWt(mol))


def vial_concentrations(df: pd.DataFrame) -> pd.DataFrame:
    """mol/L in the vial for every liquid component (PVP in g/L: a polymer), and P10 in g/L."""
    out = pd.DataFrame(index=df.index)
    out["p10_gL"] = df["p10"] / TOTAL_ML  # mg in 5 mL -> g/L
    for comp, (value, unit) in STOCKS.items():
        conc = df[comp] * value / TOTAL_ML
        if unit == "M":
            out[f"{comp}_M"] = conc
        elif comp == "pvp":
            out["pvp_gL"] = conc
        else:
            out[f"{comp}_M"] = conc / molar_mass(comp)
    return out


def load_combined() -> pd.DataFrame:
    raw = pd.read_csv(RAW / "her_data_combined.csv")  # row position = combined-file index
    df = raw.rename(columns={**COLUMNS, "Target": "h2_umol", "Who": "batch"})
    df.index.name = "combined_index"
    return df


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    from gymlab.validate.splits import read_split

    df = load_combined()
    bb = df[df["batch"] == "BB"].copy()
    sc = df[df["batch"] == "SC"].copy()
    if len(bb) != 677 or len(sc) != 432:
        raise ValueError(f"unexpected batch sizes: BB {len(bb)}, SC {len(sc)}")
    if float(sc["naoh"].to_numpy(dtype=float)[sc.index.get_loc(DROPPED_SC_INDEX)]) >= 0.0:
        raise ValueError("the D-019 row no longer has a negative NaOH amount")
    sc = sc.drop(index=DROPPED_SC_INDEX)
    if (sc[list(COLUMNS.values())] < 0).any().any() or (bb[list(COLUMNS.values())] < 0).any().any():
        raise ValueError("negative amounts remain")
    test = set(read_split(SPLIT))
    bb["bb_row"] = np.arange(len(bb))
    bb["tier"] = np.where(bb["bb_row"].isin(test), "test", "pool")
    return bb, sc


def main() -> int:
    bb, sc = build()
    OUT.mkdir(parents=True, exist_ok=True)
    bb.to_csv(OUT / "her_bb.csv", lineterminator="\n")
    sc.to_csv(OUT / "her_sc.csv", lineterminator="\n")
    print(f"BB {len(bb)} rows ({int((bb['tier'] == 'test').sum())} test), SC {len(sc)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
