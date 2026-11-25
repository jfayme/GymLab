"""The pinned environment loads on the development machine (docs/decisions.md, D-016).

Windows Smart App Control blocks unsigned native libraries without cloud reputation. RDKit
2026.9.2 was blocked; 2025.3.3 loads in full. These tests fail loudly if a future pin is
blocked, instead of letting a later step fail deep inside a submodule.
"""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path


def test_rdkit_native_modules_load() -> None:
    spec = importlib.util.find_spec("rdkit")
    assert spec is not None and spec.submodule_search_locations
    root = Path(next(iter(spec.submodule_search_locations)))
    blocked = []
    for path in root.rglob("*"):
        if path.suffix not in (".pyd", ".so"):
            continue
        parts = list(path.relative_to(root).parts)
        parts[-1] = parts[-1].split(".")[0]
        name = ".".join(["rdkit", *parts])
        try:
            importlib.import_module(name)
        except ImportError as exc:
            if "Application Control" in str(exc):
                blocked.append(name)
    assert not blocked, f"blocked by Application Control: {blocked}"


def test_rdkit_basic_chemistry() -> None:
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolDescriptors

    mol = Chem.AddHs(Chem.MolFromSmiles("CP(c1ccccc1)c1ccccc1"))
    assert AllChem.EmbedMolecule(mol, randomSeed=1) == 0
    assert rdMolDescriptors.CalcMolFormula(mol) == "C13H13P"
