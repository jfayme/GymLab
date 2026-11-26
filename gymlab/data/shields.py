"""The Shields direct-arylation data in the configuration's level names (P1.7).

``data/raw/shields/experiment_index.csv`` holds the 1,728-point grid with SMILES columns; the
ligand, base and solvent lists in the same folder name each SMILES (the names the
configuration uses). ``data/raw/shields_extended`` holds the extended set: two new ligands,
256 runs, the test tier (used once, P1.9).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
COLUMNS = ["entry", "ligand", "base", "solvent", "concentration", "temperature", "yield"]


def _names(path: Path, name_col: str, smiles_col: str) -> dict[str, str]:
    df = pd.read_csv(path)
    out = dict(zip(df[smiles_col], df[name_col], strict=True))
    if len(out) != len(df):
        raise ValueError(f"{path.name}: duplicate SMILES")
    return out


def _named(df: pd.DataFrame, ligands: dict[str, str]) -> pd.DataFrame:
    bases = _names(RAW / "shields" / "base-list.csv", "Base", "Base_SMILES")
    solvents = _names(RAW / "shields" / "solvent-list.csv", "Solvent", "Solvent_SMILES")
    out = pd.DataFrame({
        "entry": df["entry"].astype(int),
        "ligand": df["Ligand_SMILES"].map(ligands),
        "base": df["Base_SMILES"].map(bases),
        "solvent": df["Solvent_SMILES"].map(solvents),
        "concentration": df["Concentration"].astype(float),
        "temperature": df["Temp_C"].astype(float),
        "yield": pd.to_numeric(df["yield"]).astype(float),
    })  # fmt: skip
    if out.isna().any().any():
        raise ValueError("unmapped SMILES in the Shields data")
    return out.reset_index(drop=True)


def load_grid() -> pd.DataFrame:
    """The 1,728-point grid (calibration and validation tiers), row order as in the file."""
    df = pd.read_csv(RAW / "shields" / "experiment_index.csv")
    ligands = _names(RAW / "shields" / "ligand-list.csv", "Ligand", "Ligand_SMILES")
    return _named(df, ligands)


def load_extended() -> pd.DataFrame:
    """The extended EDBO set (test tier): 2 new ligands × the same bases, solvents, conditions."""
    df = pd.read_csv(RAW / "shields_extended" / "experiment_index.csv")
    lig = pd.read_csv(RAW / "shields_extended" / "ligand-boltzmann_dft.csv")
    ligands = dict(zip(lig["ligand_SMILES"], lig["ligand_file_name"], strict=True))
    return _named(df, ligands)
