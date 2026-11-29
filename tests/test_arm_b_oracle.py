"""Arm B's oracle (D-095): its worlds, the selection rule it copies, and one world end to end."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import gymlab.audit.arm_b_oracle as orc
import gymlab.audit.data_requirements as dr
from gymlab.calibrate.select import SELECTED_MAX
from gymlab.config import load_config
from gymlab.descriptors.lookup import phosphine_path

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")
KRAKEN = pytest.mark.skipif(not phosphine_path(CFG.catalogue).exists(),
                            reason="kraken table not built")  # fmt: skip


def test_the_oracle_reads_the_grids_worlds() -> None:
    ts = orc.tasks()
    assert len(ts) == 2 * 3 * 4 * 10 == len({orc.key_of(t) for t in ts})
    g = orc.grid_task(ts[0])
    assert (g["n"], g["noise"], g["p0"]) == (400, "low", 1.0)
    assert dr.world_seed(g) == dr.world_seed({**g, "p0": 5.0})  # the grid's world, whatever p0


def test_the_selection_copies_the_models_rule() -> None:
    rng = np.random.default_rng(0)
    names = [f"d{j}" for j in range(8)]
    centre = np.array([3.0, -2.5, 2.0, 1.5, 1.0, 0.0, 0.05, -0.05])
    draws = centre + rng.normal(0.0, 0.3, size=(4000, 8))
    sel = orc.select(draws, names)
    assert list(sel) == ["d0", "d1", "d2", "d3"] and len(sel) == SELECTED_MAX  # d4 capped
    assert sel["d1"] < 0
    assert orc.sign_recall(sel, {"d0": 1.0, "d1": 1.0}) == 0.5  # d1 has the wrong sign
    assert orc.sign_recall(sel, {"d5": 1.0}) == 0.0


@KRAKEN
def test_one_world_the_slopes_alone_are_recovered(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("numpyro")
    monkeypatch.setattr(orc, "WARMUP", 400)
    monkeypatch.setattr(orc, "SAMPLES", 400)
    t = {"pool": "domain", "L": 12, "k": 1, "i": 0}
    c = orc.context("domain")
    w = dr.world_and_data(orc.grid_task(t), c)
    eff = orc.ligand_effects(w, c)
    assert eff["x"].shape == (12, 20) and eff["full"].shape == eff["slopes"].shape == (12,)
    beta = np.array([w["truth"].get(r, 0.0) for r in eff["names"]])
    expect = eff["x"] @ beta
    assert np.allclose(eff["slopes"], expect - expect.mean())  # the planted part, exactly
    assert np.std(eff["full"]) > np.std(eff["slopes"])  # the world's corrections add to it
    draws, _ = orc.fit_slopes(eff["x"], eff["slopes"], robust=False, seed=w["ws"])
    assert orc.sign_recall(orc.select(draws, eff["names"]), w["truth"]) == 1.0
    with pytest.raises(ValueError, match="unknown pool"):
        orc.context("random")
    assert len(orc.context("catalogue")["pool"]) > len(c["pool"])
