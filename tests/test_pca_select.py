"""Outcome-free representative descriptors (D-075) and catalogue v1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gymlab.descriptors.pca_select import curate, representatives

ROOT = Path(__file__).resolve().parents[1]


def test_one_representative_per_group_of_correlated_descriptors() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(size=(500, 3))  # three independent properties
    cols = {}
    for g in range(3):
        for j in range(4):  # four noisy variants of each property
            cols[f"p{g}_{j}"] = base[:, g] * (1 + 0.1 * j) + rng.normal(0, 0.05, 500)
    table = pd.DataFrame(cols)
    table["constant"] = 1.0
    table["copy"] = table["p0_0"]
    cur = curate(table)
    assert "constant" not in cur and "copy" not in cur
    sel = representatives(cur, variance=0.9)
    assert sel.components == 3
    assert sorted(c.split("_")[0] for c in sel.chosen) == ["p0", "p1", "p2"]
    assert representatives(cur, variance=0.9).chosen == sel.chosen  # deterministic


def test_curation_keeps_only_descriptors_known_for_the_required_levels() -> None:
    table = pd.DataFrame(
        {"a": [1.0, 2, 3, 4, 5, 6], "b": [1.0, np.nan, 3, 4, 5, 6], "c": [0.0, 0, 0, 0, 0, 1]},
        index=list("uvwxyz"),
    )  # c varies, but its IQR is 0
    table = table.rename(index={"v": "x", "x": "v"})
    assert list(curate(table, required=["x"], max_missing=0.5).columns) == ["a"]  # c: IQR 0


def test_catalogue_v1_encodes_the_shields_levels() -> None:
    from gymlab.config import load_config
    from gymlab.descriptors.lookup import level_descriptors, phosphine_path
    from gymlab.descriptors.scaling import read_scaling

    if not phosphine_path("v1").exists():
        pytest.skip("catalogue v1 tables not built (python -m gymlab.descriptors.build_v1)")
    phos = pd.read_csv(phosphine_path("v1"), index_col=0)
    chosen = [c for c in phos.columns if c != "smiles"]
    scale = read_scaling(ROOT / "gymlab" / "descriptors" / "tables" / "scaling_v1.json")
    assert set(scale["phosphine"]) == set(chosen) and len(chosen) >= 10
    assert set(scale["solvent"]) == {"dielectric", "hba"}
    cfg = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")
    factors = dict(cfg.factors)
    factors["ligand"] = factors["ligand"].model_copy(update={"descriptors": chosen})
    factors["solvent"] = factors["solvent"].model_copy(
        update={"descriptors": ["dielectric", "hba"]}
    )
    v3 = cfg.model_copy(update={"factors": factors, "catalogue": "v1", "signs": {}})
    z = level_descriptors(v3)
    assert z["ligand"].shape == (12, len(chosen)) and np.isfinite(z["ligand"].to_numpy()).all()
    assert z["solvent"].shape == (4, 2) and np.isfinite(z["solvent"].to_numpy()).all()
    assert z["solvent"]["hba"].idxmin() == "p-Xylene"  # no acceptor site: the lowest HBA
