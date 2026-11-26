"""Viewer export (P1.10; Section 10): every exported truth value equals truth() for its design."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from gymlab.config import load_config
from gymlab.viz.build import render
from gymlab.viz.export import export_world
from gymlab.worlds.design import candidate_pool
from gymlab.worlds.sampler import prior_world
from gymlab.worlds.truth import truth

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")


def test_every_exported_truth_value_equals_truth() -> None:
    world = prior_world(CFG, seed=3)
    data = export_world(world, fine=12)
    pool = candidate_pool(CFG)
    d = data["pool"]["designs"]
    exported = pd.DataFrame({c: d[c] for c in pool.columns}).astype(pool.dtypes.to_dict())
    pd.testing.assert_frame_equal(exported, pool.reset_index(drop=True), check_dtype=False)
    assert np.allclose(data["pool"]["truth"], truth(world, pool), atol=1e-6)
    for s in data["surfaces"]:
        best = pool.iloc[data["optima"]["best"]]
        for key, levels in (("slice", None), ("profile", "max")):
            for i in (0, 5, 11):
                for j in (0, 7, 11):
                    design = {f: best[f] for f in pool.columns}
                    design[s["x"]], design[s["y"]] = s["xs"][i], s["ys"][j]
                    if levels is None:
                        v = truth(world, pd.DataFrame([design])[pool.columns])[0]
                    else:
                        combos = pool[["ligand", "base", "solvent"]].drop_duplicates()
                        rows = pd.DataFrame([{**design, **c} for c in combos.to_dict("records")])
                        v = truth(world, rows[pool.columns]).max()
                    assert abs(s[key][i][j] - v) < 1e-5, (key, i, j)
    for sl in data["slices"]:
        best = pool.iloc[data["optima"]["best"]].to_dict()
        for i in (0, 6, 11):
            design = {**best, sl["factor"]: sl["values"][i]}
            assert (
                abs(sl["truth"][i] - truth(world, pd.DataFrame([design])[pool.columns])[0]) < 1e-5
            )


def test_rendered_viewer_is_self_contained() -> None:
    data = export_world(prior_world(CFG, seed=4), fine=6)
    html = render(data)
    assert "/*__DATA__*/" not in html and "/*__THREE__*/" not in html
    assert "<script src=" not in html and "https://" not in html.split("<script>")[0]
    payload = html.split("const D = ")[1].split(";\nconst css")[0]
    assert json.loads(payload.replace("<\\/", "</"))["world_id"] == data["world_id"]
