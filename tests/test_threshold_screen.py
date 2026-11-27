"""Activity-cliff screen and data-proposed gates (D-047)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pymc as pm

from gymlab.calibrate.model import build_model, model_spec, world_params
from gymlab.calibrate.priors import load_priors
from gymlab.calibrate.select import gate_candidates
from gymlab.calibrate.threshold_screen import mcc_split, screen
from gymlab.config import load_config
from gymlab.config.schema import OperatorSetting
from gymlab.worlds.design import DesignEncoder, candidate_pool, synthetic_z_tables
from gymlab.worlds.truth import true_yield

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")
PRIORS = load_priors(CFG.chemistry)
# an electronic ligand descriptor, as v0's vmin was; one of version 3's 20 candidates (D-075)
GATED = "ligand.nbo_lp_P_e_boltz"


def synthetic(n: int, cliff: float | None, sign: float, seed: int) -> tuple:
    """Rows over 12 'ligand' levels (descriptor A, 2 more descriptors) and 4 'base' levels."""
    rng = np.random.default_rng(seed)
    a_levels = np.linspace(-1.5, 1.5, 12)
    lig = rng.integers(0, 12, n)
    base = rng.integers(0, 4, n)
    z = np.column_stack([a_levels[lig], rng.normal(size=12)[lig], rng.normal(size=4)[base]])
    names = ("ligand.a", "ligand.b", "base.c")
    level_index = np.column_stack([lig, base])
    if cliff is None:
        y = rng.uniform(0, 80, n)
    else:
        on = (sign * (z[:, 0] - cliff)) > 0
        y = np.where(on, rng.uniform(40, 90, n), rng.uniform(0, 5, n))
    return z, names, level_index, ("ligand", "base"), y


def test_screen_finds_a_planted_cliff_with_direction_and_cut() -> None:
    for sign in (1.0, -1.0):
        z, names, lv, comps, y = synthetic(50, cliff=0.3, sign=sign, seed=1)
        noms = screen(z, names, lv, comps, y, lod=1.0, seed=2, permutations=200)
        assert noms and noms[0].descriptor == "ligand.a" and noms[0].sign == sign
        assert abs(noms[0].cut - 0.3) < 0.3 and noms[0].p < 0.05


def test_screen_is_quiet_on_noise_and_skips_factors_with_few_levels() -> None:
    hits = 0
    for seed in range(10):
        z, names, lv, comps, y = synthetic(50, cliff=None, sign=1.0, seed=seed)
        noms = screen(z, names, lv, comps, y, lod=1.0, seed=seed, permutations=200)
        hits += bool(noms)
        assert all(n.descriptor != "base.c" for n in noms)  # 4 levels: never screened
    assert hits <= 2  # family-wise alpha 0.05 over the search; 10 null data sets


def test_gate_candidates_rescreen_on_each_fold_and_agree_with_the_world() -> None:
    # the screen limited to the planted descriptor: over version 3's 20 ligand candidates the
    # family-wise permutation test cannot reach p < 0.05 even for this perfect cliff on 7 of 12
    # ligands (minimum p about 0.049; D-077, open), and this test is about the mechanics
    cfg = CFG.model_copy(update={"operators": {**CFG.operators, "threshold": OperatorSetting(
        mode="infer", on=GATED, target="cat", sign="open")}})  # fmt: skip
    enc = DesignEncoder(cfg, synthetic_z_tables(cfg, seed=4))
    pool = candidate_pool(cfg)
    spec = model_spec(cfg, enc, PRIORS)
    assert spec.gate is None  # infer: no gate in the base model
    rows = np.random.default_rng(0).choice(len(pool), 60, replace=False)
    e = enc.encode(pool.iloc[rows])
    col = spec.descriptor_names.index(GATED)
    y = np.where(e.z[:, col] < 0.0, 60.0, 0.0) + np.random.default_rng(1).uniform(0, 5, 60)
    cands = gate_candidates(cfg, spec, PRIORS, e, y, seed=3)
    assert cands and cands[0].name == f"gate:{GATED}-" and cands[0].per_fold is not None
    train = np.ones(60, dtype=bool)
    train[:6] = False
    fold = cands[0].per_fold(train)
    assert fold is not None and fold["extra_gates"][0][0] == GATED
    gated = spec.with_structure(**cands[0].changes)
    e_pool = enc.encode(pool.iloc[:300])
    with build_model(gated, PRIORS, e_pool, pool=e_pool):
        prior = pm.sample_prior_predictive(draws=2, random_seed=4).prior
    for i in range(2):
        draw = {k: prior[k].values[0, i] for k in prior.data_vars}
        assert (
            np.max(np.abs(draw["mu_pool"] - true_yield(world_params(gated, draw), e_pool))) < 1e-8
        )


def test_mcc_split_ignores_a_single_borderline_active_run() -> None:
    """The case the gate-recovery study found (D-053): one run at 11% below a plain cliff."""
    z = np.r_[np.full(8, -0.7), np.full(5, -0.4), np.full(10, -0.1), np.full(10, 0.4)]
    y = np.r_[[11.0] + [1.0] * 7, [6.0] * 5, [60.0] * 10, [80.0] * 10]
    split = mcc_split(z, y >= 10.0)
    assert -0.4 < split.threshold < -0.1 and split.sign == 1.0 and split.mcc > 0.9


def test_two_gates_on_different_components_multiply_and_agree_with_the_world() -> None:
    """Ullmann-type cliffs on two components at once (AND logic), model against world."""
    lit = CFG.with_literature()  # keeps the configuration's own gate alongside the two
    enc = DesignEncoder(lit, synthetic_z_tables(lit, seed=4))
    spec = model_spec(lit, enc, PRIORS).with_structure(extra_gates=(
        (GATED, -1.0, ("cat",), 0.0, 0.5),
        ("base.anion_volume", 1.0, ("cat",), 0.2, 0.5)))  # fmt: skip
    assert spec.structure_label == f"gate:{GATED}- + gate:base.anion_volume+"
    e_pool = enc.encode(candidate_pool(CFG).iloc[::6])
    with build_model(spec, PRIORS, e_pool, pool=e_pool) as m:
        names = {v.name for v in m.free_RVs}
        prior = pm.sample_prior_predictive(draws=2, random_seed=8).prior
    assert {"gate_theta", "gate_theta_1", "gate_theta_2"} <= names  # config gate kept, two added
    for i in range(2):
        draw = {k: prior[k].values[0, i] for k in prior.data_vars}
        wp = world_params(spec, draw)
        assert len(wp.extra_gates) == 2
        assert np.max(np.abs(draw["mu_pool"] - true_yield(wp, e_pool))) < 1e-8
