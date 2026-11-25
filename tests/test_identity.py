"""Molecule identity rules used to match ligands across EDBO and kraken."""

from __future__ import annotations

import pytest

from gymlab.descriptors.identity import Identity, UnparsableSmilesError, index_library, match

P_FUR3_KEKULE = "P(C1=CC=CO1)(C2=CC=CO2)C3=CC=CO3"  # EDBO spelling
P_FUR3_AROMATIC = "c1coc(P(c2ccco2)c2ccco2)c1"  # kraken spelling


def test_kekule_and_aromatic_spellings_match() -> None:
    a, b = Identity.from_smiles(P_FUR3_KEKULE), Identity.from_smiles(P_FUR3_AROMATIC)
    assert a.canonical_flat == b.canonical_flat
    assert a.inchikey14 == b.inchikey14


def test_stereochemistry_is_ignored() -> None:
    a = Identity.from_smiles("C[C@]12C[C@@]3(C)O[C@](C)(C[C@@](C)(O1)O3)P2c1ccccc1")
    b = Identity.from_smiles("CC12CC3(C)OC(C)(CC(C)(O1)O3)P2c1ccccc1")
    assert a.canonical_flat == b.canonical_flat


def test_salt_does_not_match_free_phosphine() -> None:
    free = "P(C1CCCCC1)(C2CCCCC2)C3CCCCC3"
    salt = "[PH+](C1CCCCC1)(C2CCCCC2)C3CCCCC3.F[B-](F)(F)F"
    index, _ = index_library([("pcy3", free)])
    assert match(free, index) == ["pcy3"]
    assert match(salt, index) == []


def test_unparsable_entries_are_reported() -> None:
    index, unparsed = index_library([("ok", "CP(C)C"), ("bad", "C1CC(")])
    assert unparsed == ["bad"]
    assert match("PC(C)", {}) == []
    with pytest.raises(UnparsableSmilesError):
        Identity.from_smiles("C1CC(")
    assert match("CP(C)C", index) == ["ok"]
