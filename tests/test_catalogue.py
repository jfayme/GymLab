"""Descriptor catalogue v0 (P0.4): every value sourced, scaling reproducible, Shields covered."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from gymlab.config import load_config
from gymlab.descriptors.build import SCALED, anion_volume
from gymlab.descriptors.catalogue import (
    PHOSPHINE_DESCRIPTORS,
    TABLES,
    Catalogue,
    load_catalogue,
    phosphine_table,
)
from gymlab.descriptors.scaling import Scale, class_scaling, read_scaling, standardise

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cat() -> Catalogue:
    return load_catalogue()


def test_every_value_has_a_known_source(cat: Catalogue) -> None:
    for cname, cls in cat.classes.items():
        for ename, entry in cls.entries.items():
            for d, val in entry.values.items():
                if val.value is not None:
                    assert cat.source_of(cname, ename, d) in cat.sources


def test_value_without_source_is_rejected(cat: Catalogue) -> None:
    raw = cat.model_dump()
    raw["classes"]["photocatalyst_dye"]["entries"]["p10"]["values"]["lambda_max"] = {"value": 450.0}
    with pytest.raises(ValidationError, match="value without a source"):
        Catalogue.model_validate(raw)


def test_missing_value_needs_a_note(cat: Catalogue) -> None:
    raw = cat.model_dump()
    raw["classes"]["salt_surfactant_polymer"]["entries"]["pvp"]["values"]["molar_mass"] = {
        "value": None
    }
    with pytest.raises(ValidationError, match="needs a note"):
        Catalogue.model_validate(raw)


def test_scaling_file_matches_tabulated_and_computed_values(cat: Catalogue) -> None:
    stored = read_scaling(TABLES / "scaling_v0.json")
    computed = pd.read_csv(TABLES / "computed_v0.csv").set_index("entry")["value"]
    for cls, descriptors in SCALED.items():
        table = cat.wide(cls)
        if cls == "anion":
            table["anion_volume"] = computed
        assert class_scaling(table, descriptors) == stored[cls]
    assert set(stored["phosphine"]) == {d.name for d in PHOSPHINE_DESCRIPTORS}


def test_standardise_uses_median_and_iqr() -> None:
    scale = Scale(median=10.0, iqr=4.0, n=9, q25=8.0, q75=12.0)
    assert standardise(14.0, scale) == 1.0
    assert standardise(10.0, scale) == 0.0


def test_scaling_refuses_tiny_or_flat_classes() -> None:
    with pytest.raises(ValueError, match="at least"):
        class_scaling(pd.DataFrame({"x": [1.0, 2.0, 3.0]}), ["x"])
    with pytest.raises(ValueError, match="interquartile range is zero"):
        class_scaling(pd.DataFrame({"x": [0.0] * 9 + [1.0]}), ["x"])


def test_anion_volumes_are_reproducible(cat: Catalogue) -> None:
    stored = pd.read_csv(TABLES / "computed_v0.csv").set_index("entry")
    for key in ("acetate", "pivalate"):
        smiles = cat.classes["anion"].entries[key].smiles
        assert smiles is not None
        volume, field = anion_volume(smiles)
        # Same seed and pinned RDKit; allow last-digit differences between platforms.
        assert abs(volume - stored.loc[key, "value"]) <= 0.5
        assert field == stored.loc[key, "force_field"]
    assert stored.loc["pivalate", "value"] > stored.loc["acetate", "value"]


def test_shields_levels_and_descriptors_are_covered() -> None:
    """The configuration's catalogue version (v1 for model version 3, D-075) maps every level and
    holds every descriptor the configuration names."""
    config = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")
    version = config.catalogue
    cat = load_catalogue(version)
    with open(TABLES / f"shields_levels_{version}.csv", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    # the phosphine descriptors the version can standardise (v1: the 20 representatives)
    phosphine = set(read_scaling(TABLES / f"scaling_{version}.json")["phosphine"])
    for factor in ("ligand", "base", "solvent"):
        levels = config.factors[factor].levels
        assert isinstance(levels, list)
        mapped = {r["level"] for r in rows if r["factor"] == factor}
        assert mapped == set(levels), factor
        classes = {r["class"] for r in rows if r["factor"] == factor}
        known = set().union(
            *(
                phosphine
                if c == "phosphine"
                else set(cat.classes[c].descriptors) | ({"anion_volume"} if c == "anion" else set())
                for c in classes
            )
        )
        missing = set(config.factors[factor].descriptors) - known
        assert not missing, f"{factor}: descriptors not in the catalogue: {missing}"
    for r in rows:
        if r["class"] != "phosphine":
            assert r["entry"] in cat.classes[r["class"]].entries


@pytest.mark.data
def test_kraken_values_present_for_shields_ligands() -> None:
    xlsx = ROOT / "data" / "raw" / "kraken" / "descriptors.xlsx"
    if not xlsx.exists():
        pytest.skip("data/raw not populated")
    phos = phosphine_table(xlsx)
    with open(TABLES / "shields_levels_v0.csv", encoding="utf-8") as handle:
        ids = [r["entry"] for r in csv.DictReader(handle) if r["class"] == "phosphine"]
    sub = phos.loc[ids, [d.name for d in PHOSPHINE_DESCRIPTORS]]
    assert not sub.isna().any().any()
    assert len(phos) == 1558
