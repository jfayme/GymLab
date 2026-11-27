"""Validation protocol pieces (P1.7): subsamples, metrics, GP baseline, landscape fingerprint.

All tests use synthetic outcomes; none reads the real yields.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gymlab.baselines.gp import fit_predict
from gymlab.config import load_config
from gymlab.validate.metrics import (
    Predictions,
    reported_quantiles,
    subsample_metrics,
    summarise,
    top_set,
)
from gymlab.validate.subsample import features, greedy_maximin, plan
from gymlab.viz.fingerprint import (
    basins,
    candidate_graph,
    correlation_length,
    fingerprint,
    interaction_share,
    local_optima,
)
from gymlab.worlds.design import DesignEncoder, candidate_pool, synthetic_z_tables

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")
POOL = candidate_pool(CFG)
ENC = DesignEncoder(CFG, synthetic_z_tables(CFG, seed=4))
E = ENC.encode(POOL)
COMP, COND = ["ligand", "base", "solvent"], ["concentration", "temperature"]


def test_subsample_plan_counts_and_seeding() -> None:
    x = features(POOL, E, COMP, COND)
    subs = plan(len(POOL), x)
    assert len(subs) == 100
    counts = pd.Series([(s.n_cal, s.kind) for s in subs]).value_counts()
    assert counts[(50, "random")] == 30 and counts[(50, "spacefill")] == 30
    assert counts[(25, "random")] == 10 and counts[(100, "spacefill")] == 10
    assert all(len(set(s.rows)) == s.n_cal for s in subs)
    assert [s.rows for s in plan(len(POOL), x)] == [s.rows for s in subs]
    assert len({s.rows for s in subs}) == 100


def test_maximin_spreads_better_than_random() -> None:
    x = features(POOL, E, COMP, COND)
    rng = np.random.default_rng(1)

    def min_dist(rows: list[int]) -> float:
        d = np.linalg.norm(x[rows][:, None] - x[rows][None], axis=-1)
        return float(d[np.triu_indices(len(rows), 1)].min())

    fill = greedy_maximin(x, 50, rng)
    rand = list(rng.choice(len(x), 50, replace=False))
    assert min_dist(fill) > min_dist(rand)
    # one-hot levels are at unit distance
    assert np.isclose(np.linalg.norm(x[0, -20:] - x[1728 // 12 * 1, -20:]), 1.0)


def test_top_set_keeps_ties_and_metrics_on_perfect_predictions() -> None:
    y = np.array([0.0] * 50 + list(np.linspace(1, 99, 50)))
    assert set(top_set(y, 0.05)) == set(range(95, 100))
    rng = np.random.default_rng(0)
    yy = np.round(rng.uniform(0, 100, len(POOL)) * (rng.random(len(POOL)) > 0.3), 1)
    val = np.ones(len(POOL), dtype=bool)
    val[:50] = False
    nv = int(val.sum())
    perfect = Predictions(mean=yy, q05=yy[val] - 1, q95=yy[val] + 1,
                          p_zero=(yy[val] == 0).astype(float))  # fmt: skip
    levels = {"ligand": pd.DataFrame({"d": np.arange(12.0)},
                                     index=[str(v) for v in POOL["ligand"].unique()])}  # fmt: skip
    m = subsample_metrics(POOL, yy, val, perfect, 1.0, COMP, levels)
    assert m["M1_spearman"] > 0.999 and m["M2_top5_recall"] == 1.0 and m["M3_best_in_top5"]
    assert m["M4_mae"] == 0.0 and m["M5_coverage90"] == 1.0 and m["M6_deadzone_auc"] == 1.0
    assert m["M7a_all"]
    s = summarise([0.1, 0.5, 0.9, float("nan")])
    assert s["n"] == 3 and s["median"] == 0.5 and s["ci_lo"] <= 0.5 <= s["ci_hi"]
    assert nv == len(perfect.q05)


def test_reported_quantiles_censor_like_measurements() -> None:
    draws = np.array([[0.5, 50.0], [0.2, 52.0], [2.0, 101.0], [0.1, 49.0]])
    lo, hi, p0 = reported_quantiles(draws, lod=1.0)
    assert lo[0] == 0.0 and p0[0] == 0.75 and hi[1] <= 100.0


def test_gp_baseline_fits_a_smooth_surface() -> None:
    rng = np.random.default_rng(2)
    x = rng.uniform(-1, 1, (300, 2))
    y = 50 + 30 * np.sin(2 * x[:, 0]) + 10 * x[:, 1]
    val = np.ones(300, dtype=bool)
    val[:60] = False
    p = fit_predict(x[:60], y[:60], x, val, lod=1.0, seed=0)
    assert np.corrcoef(p.mean[val], y[val])[0, 1] > 0.95
    assert 0.8 <= np.mean((y[val] >= p.q05) & (y[val] <= p.q95)) <= 1.0


def test_fingerprint_on_a_tiny_grid() -> None:
    d = pd.DataFrame([(a, t) for a in "xyz" for t in (1, 2, 3)], columns=["cat", "temp"])
    g = candidate_graph(d, ["cat"], ["temp"])
    # (x, 2) neighbours: (y, 2), (z, 2), (x, 1), (x, 3)
    assert set(g.neighbours[1].tolist()) == {4, 7, 0, 2}
    y = np.array([1.0, 5, 2, 0, 1, 0, 3, 2, 9])
    assert set(local_optima(y, g).tolist()) == {1, 6, 8}  # (z, 1) = 3 beats 1, 0 and 2
    ends = basins(y, g)
    assert ends[8] == 8 and ends[5] == 8 and ends[0] == 1
    fp = fingerprint(d, y, ["cat"], ["temp"])
    assert fp["local_optima"] == 3 and 0.0 < fp["global_basin_share"] < 1.0
    # additive landscape on the logit scale: no interaction
    t = np.add.outer([0.0, 1.0, 2.0], [0.0, 0.5, 1.5]).ravel()
    additive = 101.0 / (1.0 + np.exp(-t)) - 0.5
    assert abs(interaction_share(d, additive, ["cat", "temp"])) < 1e-12
    assert np.isnan(correlation_length(y, g))  # rugged: rho(1) < 0, length undefined
    smooth = d["temp"].to_numpy(float) * 10 + d["cat"].map({"x": 0, "y": 1, "z": 2}).to_numpy()
    assert correlation_length(smooth, g) > 0.5


def test_report_is_written_under_its_own_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: a loop variable once shadowed the report name and sent the report to M6.md."""
    import json

    import gymlab.validate.report as rep

    grey = {"M1_spearman": 0.7, "M1_spearman_nonzero": 0.6, "M1_kendall_tau_b": 0.5,
            "M2_top5_recall": 0.45, "M3_best_percentile": 98.0, "M3_best_in_top5": True,
            "M4_mae": 12.0, "M5_coverage90": 0.9, "M6_deadzone_auc": 0.9, "M7a_all": True,
            "M7b_all": True}  # fmt: skip
    folder = tmp_path / "v9"
    folder.mkdir()
    for i in range(3):
        rec = {"key": f"n50_random_{i:02d}", "n_cal": 50, "accepted": True, "method": "loo",
               "selection": {"structure": "base"}, "grey": grey, "gp_descriptors": grey,
               "gp_onehot": grey, "mechanistic_share": 0.3,
               "identifiability": {"prior_driven": [], "high_correlation": []}}  # fmt: skip
        (folder / f"{rec['key']}.json").write_text(json.dumps(rec), encoding="utf-8")
    (folder / "n50_random_03.error.txt").write_text("Traceback ...", encoding="utf-8")
    (tmp_path / "reports").mkdir()
    monkeypatch.setattr(rep, "ROOT", tmp_path)
    text = rep.write_report(folder, 9, report_name="phase1_validation_test")
    assert sorted(p.name for p in (tmp_path / "reports").iterdir()) == ["phase1_validation_test.md"]
    # a subsample that raised an error is named, not hidden as "not run" (D-059)
    assert "Raised an error, no result" in text and "`n50_random_03`" in text
    # P1.8 has its place in the report, before M9 and M10 (D-063)
    assert text.index("## Sensitivity analyses (P1.8)") < text.index("## M9") < text.index("## M10")


def test_seeds_follow_the_whole_plan_whatever_the_filter(tmp_path: Path) -> None:
    """D-060: a run limited by --only gives a subsample its full-plan seed."""
    from gymlab.validate.protocol import tasks

    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "chemistry"
                      / "shields_direct_arylation.yaml")  # fmt: skip
    pool = candidate_pool(cfg)
    subs = plan(len(pool), np.random.default_rng(0).normal(size=(len(pool), 3)))
    _, full = tasks(subs, tmp_path, 2, 100, None, "x")
    seed_of = {t[0]: t[3] for t in full}
    for only in ("n50", "n25", "n100"):
        chosen, todo = tasks(subs, tmp_path, 2, 100, only, "x")
        assert len(chosen) == len(todo) and all(t[3] == seed_of[t[0]] for t in todo)
    assert len(set(seed_of.values())) == len(subs) == 100
    (tmp_path / "n25_random_00.json").write_text("{}", encoding="utf-8")
    assert len(tasks(subs, tmp_path, 2, 100, "n25", "x")[1]) == 19  # finished work is skipped


def test_lod_variants_change_the_configuration_too() -> None:
    """D-063: since D-056 the configuration's censor_low is the detection limit and the priors
    must agree; a variant that changed only the priors failed every fit on 27 November."""
    import gymlab.validate.sensitivity as s

    try:
        c = s.variant_context("lod_0.5")
    except FileNotFoundError:
        pytest.skip("the Shields grid is git-ignored and absent here")
    assert c["spec"].lod == 0.5 and c["cfg"].measurement.censor_low == 0.5
    assert s.variant_context("lod_2")["spec"].lod == 2.0


def test_a_validation_version_must_match_the_model_version() -> None:
    from gymlab.validate.protocol import check_version

    check_version("shields_direct_arylation", 3)  # version 3 (D-075)
    for old in (1, 2):
        with pytest.raises(SystemExit, match="model version 3"):
            check_version("shields_direct_arylation", old)


def test_version_3_skips_the_alternative_descriptor_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PI, D-078: version 3 lists no alternative descriptor set, so P1.8 does not run that
    variant; the other variants keep their index in VARIANTS, so their seeds do not move."""
    import gymlab.validate.sensitivity as s

    assert "alt_descriptors" in s.VARIANTS and "alt_descriptors" not in s.variants()
    assert len(s.variants()) == len(s.VARIANTS) - 1
    seen: list[tuple[str, int]] = []

    def fake_tasks(worker: Any, todo: list[Any], workers: int) -> list[Any]:
        seen.extend((t[0], t[3]) for t in todo)
        return []

    monkeypatch.setattr(s, "OUT", tmp_path)
    monkeypatch.setattr(s, "run_tasks", fake_tasks)
    s.run(3, 1, 1000)
    assert {v for v, _ in seen} == set(s.variants())
    i = s.VARIANTS.index("template_T2")
    assert ("template_T2", 1000 + 100 * i) in seen  # its seed as when every variant ran


def test_version_3_appends_arm_a_learning_curve_without_moving_earlier_subsamples() -> None:
    """D-075: n_cal 200, 400 and 800, ten of each kind, after the 100 earlier subsamples, which
    keep their rows and places (so their seeds); at 800 the validation tier keeps 928 points."""
    from gymlab.validate.subsample import LEARNING_CURVE_V3, PLAN

    x = features(POOL, ENC.encode(POOL), ["ligand", "base", "solvent"],
                 ["concentration", "temperature"])  # fmt: skip
    base = plan(len(POOL), x)
    longer = plan(len(POOL), x, sizes=PLAN + LEARNING_CURVE_V3)
    assert len(base) == 100 and len(longer) == 160
    assert [s.rows for s in longer[:100]] == [s.rows for s in base]
    added = [n for n, c in LEARNING_CURVE_V3 for _ in range(2 * c)]  # random and space-filling
    assert [s.n_cal for s in longer[100:]] == added
    assert len(POOL) - 800 == 928


def test_the_learning_curve_reports_what_is_selected_in_half_the_fits() -> None:
    from gymlab.validate.report import _often_selected

    recs = [{"selection": {"selected": s}} for s in
            (["ligand.a", "ligand.b"], ["ligand.a"], ["ligand.a", "ligand.c"], [])]  # fmt: skip
    assert _often_selected(recs) == "ligand.a (75%)"
    assert _often_selected([{"selection": {"structure": "base"}}]) == "—"  # version 2 records
    assert _often_selected([{"selection": {"selected": []}}]) == "none"
