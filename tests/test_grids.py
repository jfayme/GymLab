"""Grid loading by configuration (P1.11): Olympus folders read with their own column names."""

from __future__ import annotations

from pathlib import Path

import pytest

from gymlab.data.grids import load_olympus, olympus_columns

ROOT = Path(__file__).resolve().parents[1]
OLY = ROOT / "data" / "raw" / "olympus"


@pytest.mark.data
@pytest.mark.parametrize(("name", "n", "params"), [
    ("buchwald_a", 792, ["aryl_halide", "additive", "base", "ligand"]),
    ("suzuki_edbo", 3696, ["electrophile", "nucleophile", "base", "ligand", "solvent"]),
    ("suzuki_i", 89, ["ligand", "res_time", "temperature", "catalyst_loading"]),
])  # fmt: skip
def test_olympus_grids_load_with_config_names(name: str, n: int, params: list[str]) -> None:
    if not (OLY / name / "data.csv").exists():
        pytest.skip("data/raw not populated (run: python -m gymlab.data.raw sync)")
    assert olympus_columns(OLY / name)[0] == params
    grid = load_olympus(OLY / name)
    assert len(grid) == n and list(grid.columns) == [*params, "yield"]
    assert grid.isna().sum().sum() == 0
    if name != "suzuki_i":  # the two P1.11 candidates are complete factorial grids
        assert len(grid[params].drop_duplicates()) == n
