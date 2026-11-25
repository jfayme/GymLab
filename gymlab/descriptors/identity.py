"""Molecule identity across sources (EDBO, kraken, tables), with RDKit.

Two SMILES name the same compound for catalogue purposes when they have the same
constitution: equal canonical SMILES without stereochemistry. The first block of the
InChIKey (connectivity and hydrogens, no stereo) is computed as an independent check.
Stereochemistry is ignored on purpose (kraken and EDBO do not always encode it the same
way); salts written with a counter-ion do not match the free compound.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


class UnparsableSmilesError(ValueError):
    pass


@dataclass(frozen=True)
class Identity:
    smiles: str
    canonical_flat: str
    inchikey14: str

    @classmethod
    def from_smiles(cls, smiles: str) -> Identity:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise UnparsableSmilesError(smiles)
        flat = Chem.MolToSmiles(mol, isomericSmiles=False)
        key = Chem.MolToInchiKey(mol).split("-")[0]
        return cls(smiles=smiles, canonical_flat=flat, inchikey14=key)


def index_library(entries: Iterable[tuple[str, str]]) -> tuple[dict[str, list[str]], list[str]]:
    """Map canonical flat SMILES to library IDs; also return IDs whose SMILES do not parse."""
    index: dict[str, list[str]] = {}
    unparsed: list[str] = []
    for key, smiles in entries:
        try:
            ident = Identity.from_smiles(smiles)
        except UnparsableSmilesError:
            unparsed.append(key)
            continue
        index.setdefault(ident.canonical_flat, []).append(key)
    return index, unparsed


def match(smiles: str, index: dict[str, list[str]]) -> list[str]:
    return list(index.get(Identity.from_smiles(smiles).canonical_flat, []))
