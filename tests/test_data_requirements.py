"""Arm B of the data-requirements study (D-075, D-078, D-079): tasks, planted truths and the
p0 rule. The fits themselves are not run here."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import gymlab.audit.data_requirements as dr
from gymlab.config import load_config
from gymlab.descriptors.lookup import phosphine_path
from gymlab.worlds.design import DesignEncoder, synthetic_z_tables
from gymlab.worlds.sampler import sample_prior_params

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")


def test_the_stages_have_the_preregistered_size_and_share_their_worlds_across_p0() -> None:
    p0 = dr.tasks("p0")
    assert len(p0) == 3 * 4 * 2 * 10 == 240  # p0 × k × noise × seeds at L = 12, n = 50
    assert len({dr.key_of(t) for t in p0}) == 240
    assert {(t["L"], t["n"]) for t in p0} == {(12, 50)} and {t["p0"] for t in p0} == {1, 2, 4}
    with pytest.raises(ValueError, match="choose"):
        dr.tasks("grid")
    grid = dr.tasks("grid", 2.0)
    # n = 100, 400, 800 at most half the world's grid: no 800 at L = 6 (864 designs); D-085
    assert len(grid) == (2 + 3 * 3) * 4 * 2 * 10 == 880 and {t["p0"] for t in grid} == {2.0}
    assert {t["n"] for t in grid if t["L"] == 6} == {100, 400}
    assert {t["n"] for t in grid} == {100, 400, 800}
    # the retired n = 25 fits keep the keys of the records already written
    retired = dr.retired_grid_tasks(1.0)
    assert len(retired) == 4 * 4 * 2 * 10 and {t["n"] for t in retired} == {25}
    assert dr.key_of(retired[0]) == "grid_L6_k1_n25_low_p1_00"
    # the same cell and seed index give the same world whatever p0 (paired comparison)
    seeds: dict[tuple[Any, ...], set[int]] = {(t["k"], t["noise"], t["i"]): set() for t in p0}
    for t in p0:
        seeds[(t["k"], t["noise"], t["i"])].add(dr.world_seed(t))
    assert all(len(s) == 1 for s in seeds.values())
    assert len({next(iter(s)) for s in seeds.values()}) == len(seeds)  # distinct worlds


def test_the_planted_truth_has_exactly_k_active_ligand_slopes() -> None:
    enc = DesignEncoder(CFG, synthetic_z_tables(CFG, seed=5))
    params = sample_prior_params(CFG, enc, 3)
    refs = enc.descriptor_names
    before = np.asarray(params.lfer.beta)
    for k in dr.K_VALUES:
        out, active, truth = dr.plant(params, refs, "ligand", k, 0.375,
                                      np.random.default_rng(k))  # fmt: skip
        beta = np.asarray(out.lfer.beta)
        lig = [m for m, r in enumerate(refs) if r.startswith("ligand.")]
        other = [m for m in range(len(refs)) if m not in lig]
        cat, side, dec = (params.processes.index(p) for p in ("cat", "side", "dec"))
        on = [m for m in lig if beta[cat, m] != 0.0]
        assert [refs[m] for m in on] == active and len(active) == k == len(truth)
        assert all(abs(beta[cat, m]) >= dr.SLOPE_MIN for m in on)
        assert np.all(beta[dec, lig] == 0.0)  # no deactivation slope on the ligand
        assert np.all(beta[:, [m for m in lig if m not in on]] == 0.0)  # inactive: zero
        assert np.all(beta[side, on] != 0.0)
        assert np.array_equal(beta[:, other], before[:, other])  # base and solvent untouched


def test_the_truth_restricted_to_the_fitted_ligands() -> None:
    enc = DesignEncoder(CFG, synthetic_z_tables(CFG, seed=5))
    params = sample_prior_params(CFG, enc, 3)
    out = dr.first_levels(params, "ligand", 7)
    assert out.level_effects["ligand"].shape[0] == 7
    assert out.pair_effects[("ligand", "base")].shape[:2] == (7, 4)
    assert np.array_equal(out.level_effects["base"], params.level_effects["base"])


def test_the_slope_ranking_scores_each_median_by_its_interval_width() -> None:
    """D-081: the horseshoe's AUC ranks the factor's slopes by |median| / 80% width, as ARD's
    ranks |effect| / sd; other factors' slopes are left out."""
    summary = {"ligand.a": (0.5, 1.0, 1.5), "ligand.b": (-0.2, 0.1, 0.4),
               "ligand.c": (-3.0, -1.0, 1.0), "base.x": (5.0, 6.0, 7.0)}  # fmt: skip
    slopes, auc = dr.slope_scores(summary, "ligand", ["ligand.a"])
    assert slopes == {"ligand.a": [0.5, 1.0, 1.5], "ligand.b": [-0.2, 0.1, 0.4],
                      "ligand.c": [-3.0, -1.0, 1.0]}  # fmt: skip
    assert auc == 1.0  # scores a 1.0, c 0.25, b 0.17
    assert dr.slope_scores(summary, "ligand", ["ligand.b"])[1] == 0.0
    assert dr.slope_scores(summary, "ligand", ["ligand.c"])[1] == 0.5
    assert np.isnan(dr.slope_scores(summary, "ligand", [])[1])


def test_the_ligand_measure_averages_out_everything_but_the_ligand() -> None:
    """D-087: held-out ligands ranked by mean yield; the conditions cancel."""
    lig = np.repeat(np.array(["a", "b", "c", "d"]), 3)
    cond = np.tile([0.0, 30.0, 60.0], 4)  # the same condition effect for every ligand
    measured = cond + np.repeat([10.0, 20.0, 30.0, 40.0], 3)
    pred = cond + np.repeat([1.0, 2.0, 4.0, 3.0], 3)  # c and d swapped
    s = dr.ligand_scores(pred, measured, lig)
    assert s["ligand_rho"] == pytest.approx(0.8) and s["held_out"] == 4
    assert not s["best_ligand_hit"] and s["best_ligand_rank"] == 2  # c predicted best; d is
    measured[1] = np.nan  # a failed run leaves the measured mean (a's stays 40 here)
    assert dr.ligand_scores(pred, measured, lig)["best_ligand_rank"] == 2
    assert dr.ligand_scores(measured, measured, lig)["best_ligand_hit"]
    assert dr.H_NEW == 12


def test_the_design_settling_subset_is_the_12_ligand_cells() -> None:
    """PI, D-091: the 12-ligand grid (n = 100, 400, 800) settles version 3; the rest waits."""
    sub = dr.only_L(dr.tasks("grid", 1.0), 12)
    assert len(sub) == 3 * 4 * 2 * 10 == 240 and {t["n"] for t in sub} == {100, 400, 800}
    assert dr.only_L(dr.tasks("grid", 1.0), None) == dr.tasks("grid", 1.0)


def _rec(p0: float, k: int, rho: float, sign: float = 0.5) -> dict[str, Any]:
    return {"stage": "p0", "p0": p0, "k": k, "accepted": True, "new_ligand_rho": rho,
            "sign_recall": sign}  # fmt: skip


def test_p0_is_chosen_by_its_worst_case_over_k_then_sign_recall_then_the_smaller() -> None:
    rng = np.random.default_rng(0)

    def cell(p0: float, k: int, mean: float) -> list[dict[str, Any]]:
        return [_rec(p0, k, mean + 0.01 * rng.normal()) for _ in range(20)]

    # p0 = 4 is best for k > 1 but worst at k = 1; p0 = 2 has the best worst case
    recs = []
    for k in dr.K_VALUES:
        recs += cell(1, k, 0.7 if k < 8 else 0.30)
        recs += cell(2, k, 0.6 if k < 8 else 0.50)
        recs += cell(4, k, 0.2 if k == 1 else 0.65)
    out = dr.choose(recs)
    assert out["p0"] == 2 and out["table"][2.0]["worst_k"] == 8
    # a tie within one standard error goes to sign recall, then to the smaller p0 (the same
    # new-ligand values for both p0, so their worst cases are equal)
    spread = [0.5 + 0.01 * (j % 3 - 1) for j in range(20)]
    tie = [_rec(p, k, v, 0.9 if p == 4 else 0.6)
           for p in (1, 4) for k in dr.K_VALUES for v in spread]  # fmt: skip
    assert dr.choose(tie)["p0"] == 4 and dr.choose(tie)["tied"] == [1.0, 4.0]
    same = [_rec(p, k, v, 0.6) for p in (2, 4) for k in dr.K_VALUES for v in spread]
    assert dr.choose(same)["p0"] == 2
    # a k with no accepted fit makes that p0's worst case the worst possible
    gap = [r for r in recs if not (r["p0"] == 2 and r["k"] == 8)]
    assert dr.choose(gap)["p0"] != 2


@pytest.mark.skipif(not phosphine_path(CFG.catalogue).exists(), reason="kraken table not built")
def test_a_world_never_uses_a_shields_ligand_and_holds_six_out() -> None:
    c = dr.context()
    t = dr.tasks("p0")[0]
    w = dr.world_and_data(t, c)
    assert len(w["entries"]) == t["L"] + dr.H_NEW
    assert not set(w["entries"]) & set(c["cat"].original.values())
    # PI, D-089: every Arm B ligand comes from the Shields two-gate domain (the 80 of D-086)
    assert len(c["pool"]) == 80 and all(c["cat"].inside[e] for e in w["entries"])
    assert max(dr.GRID["L"]) + dr.H_NEW <= len(c["pool"])
    assert len(w["d_l"]) == t["L"] * 4 * 4 * 3 * 3 and len(w["d_new"]) == dr.H_NEW * 144
    assert 0 < len(w["cal"]) <= t["n"] and max(w["cal"]) < len(w["d_l"])
    other = dict(t, p0=4.0)  # another p0: the same world and rows
    w2 = dr.world_and_data(other, c)
    assert w2["entries"] == w["entries"] and w2["cal"] == w["cal"]
    assert np.array_equal(w2["y_l"], w["y_l"], equal_nan=True)


def test_the_component_stage_drops_whole_factors_and_caps_n_at_half_the_grid() -> None:
    """PI, D-080: the ligand alone (108 designs at 12 ligands) or with the base (432); every n
    up to half the grid; the existing stages keep their keys and world seeds."""
    assert dr.component_cells() == [(1, 25), (1, 50), (2, 25), (2, 50), (2, 100), (2, 200)]
    comp = dr.tasks("components", 1.0)
    assert len(comp) == 6 * 4 * 2 * 10 == 480 and len({dr.key_of(t) for t in comp}) == 480
    others = {dr.key_of(t) for t in dr.tasks("p0")} | {dr.key_of(t) for t in dr.tasks("grid", 1)}
    assert not {dr.key_of(t) for t in comp} & others
    first = dr.tasks("p0")[0]
    assert dr.key_of(first) == "p0_L12_k1_n50_low_p1_00"  # as the records already written
    assert dr.world_seed(dict(first, components=3)) == dr.world_seed(first)
    assert dr.world_seed(dict(first, components=2)) != dr.world_seed(first)
    one, two = dr.reduced_config(1), dr.reduced_config(2)
    assert [n for n, f in one.factors.items() if f.role == "component"] == ["ligand"]
    assert [n for n, f in two.factors.items() if f.role == "component"] == ["ligand", "base"]
    assert "pairwise_matching" not in one.operators and one.modules.off_cycle.mode == "off"
    assert two.operators["pairwise_matching"].pairs == [("ligand", "base")]
    assert two.modules.off_cycle.component == "base"
    assert one.operators["structured_residual"].levels == ["ligand"]
    assert not any(".base." in k or ":base." in k for k in one.literature_signs)


@pytest.mark.skipif(not phosphine_path(CFG.catalogue).exists(), reason="kraken table not built")
def test_a_one_component_world_has_only_the_ligand_and_the_conditions() -> None:
    t = next(t for t in dr.tasks("components", 1.0) if t["components"] == 1)
    w = dr.world_and_data(t, dr.context())
    assert set(w["d_l"].columns) == {"ligand", "concentration", "temperature"}
    assert len(w["d_l"]) == 12 * 9 and len(w["d_new"]) == dr.H_NEW * 9
    assert len(w["cal"]) <= t["n"] <= len(w["d_l"]) / 2
