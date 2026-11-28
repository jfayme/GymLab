"""Arm B's ARD comparison (PI, D-081): the same worlds as the horseshoe, the selection rule and
the effect measure."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import gymlab.audit.ard_comparison as ac
import gymlab.audit.data_requirements as dr
from gymlab.config import load_config
from gymlab.descriptors.lookup import phosphine_path

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")


def test_every_arm_b_world_once_with_the_horseshoes_seed() -> None:
    ws = ac.worlds()
    # the grid's worlds now, plus its retired n = 25 worlds, whose ARD fits are kept (D-085)
    assert len(ws) == 80 + 880 + 320 + 480 == len({ac.world_key(t) for t in ws})
    assert {s: sum(t["source"] == s for t in ws) for s in ("p0", "grid", "components")} == {
        "p0": 80, "grid": 880 + 320, "components": 480}  # fmt: skip
    # the three p0 values of a p0-stage cell are one world, the one the horseshoe fits saw
    cell = [t for t in dr.tasks("p0") if (t["k"], t["noise"], t["i"]) == (2, "high", 3)]
    assert len({ac.world_key(t) for t in cell}) == 1 and len({dr.world_seed(t) for t in cell}) == 1


def test_the_selection_mirrors_the_horseshoes_rule() -> None:
    eff = {"a": (1.0, 0.5), "b": (-0.5, 0.1), "c": (0.1, 0.2), "d": (2.0, 0.1), "e": (0.9, 0.1),
           "f": (0.3, 0.1)}  # fmt: skip
    # clear (|mean| > 1.28 sd): a, b, d, e, f; the four largest |mean|: d, a, e, b
    assert ac.select(eff) == ["a", "b", "d", "e"]
    assert ac.select({"x": (0.1, 1.0)}) == []


def test_the_effect_finds_the_direction_and_size_of_a_linear_input() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 1.0, size=(60, 3))
    y = 40.0 * x[:, 0] + rng.normal(0.0, 1.0, size=60)  # rises with input 0 only
    gp, failed = ac.fit_gp(x, y, np.array([[0.0] * 3, [1.0] * 3]), seed=1)
    assert not failed
    pts = x[:30]
    m0, s0 = ac.effect(gp, pts, 0, 0.05)
    m1, s1 = ac.effect(gp, pts, 1, 0.05)
    assert m0 > 0 and abs(m0 - 40.0 * 0.05) < 0.5 and m0 > ac.Z_80 * s0  # about 2 yield points
    assert abs(m1) < ac.Z_80 * s1 or abs(m1) < 0.1 * m0
    ls = ac.lengthscales(gp)
    assert ls[0] < ls[1] and ls[0] < ls[2]
    assert dr.auc({"a": 3.0, "b": 1.0, "c": 2.0}, ["a"]) == 1.0


@pytest.mark.skipif(not phosphine_path(CFG.catalogue).exists(), reason="kraken table not built")
def test_one_world_end_to_end() -> None:
    t = ac.worlds()[0]
    rec = ac.run_one(t)
    w = dr.world_and_data(t, dr.context())
    assert rec["n_cal"] == len(w["cal"]) and rec["active"] == w["active"]
    assert set(rec["effects"]) == {r for r in rec["lengthscales"] if r.startswith("ligand.")}
    assert len(rec["effects"]) == 20 and len(rec["selected"]) <= ac.SELECTED_MAX
    assert np.isfinite(rec["M1"]) and np.isfinite(rec["new_ligand_rho"])
