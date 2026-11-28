"""The noise, roughness, alignment and hidden-phenomenon dials (Section 9.1, P3.1; D-067).

P3.1's acceptance: same seed gives the same world; dial 0 equals the calibrated draw; each dial
makes the world harder on average. "Harder" is measured as each dial intends: noise blurs what
an agent measures; roughness adds local optima; alignment and the hidden phenomenon move the
good region; none of them may enlarge the near-best region (keep_top).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.stats import spearmanr

from gymlab.config import load_config
from gymlab.viz.fingerprint import candidate_graph, local_optima
from gymlab.worlds.design import DesignEncoder, candidate_pool, synthetic_z_tables
from gymlab.worlds.dials import KNOWN, near_best
from gymlab.worlds.dials import mechanistic_share_with_conditions as mechanistic_share
from gymlab.worlds.measurement import OK
from gymlab.worlds.sampler import make_world, sample_prior_params
from gymlab.worlds.truth import true_yield

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")
ENC = DesignEncoder(CFG, synthetic_z_tables(CFG, seed=3))
DESIGNS = candidate_pool(CFG)
POOL = ENC.encode(DESIGNS)
SEEDS = (1, 2, 3, 4)


def world(seed: int, **dials: float):  # type: ignore[no-untyped-def]
    return make_world(CFG, sample_prior_params(CFG, ENC, seed), ENC, draw_index=-1, seed=seed,
                      dials=dials)  # fmt: skip


def test_all_plan_dials_exist() -> None:
    assert set(KNOWN) == {"sparsity", "noise", "roughness", "alignment", "hidden", "substrate"}


@pytest.mark.parametrize("dial", ["noise", "roughness", "alignment", "hidden"])
def test_same_seed_same_world_and_dial_zero_is_calibrated(dial: str) -> None:
    a, b = world(2, **{dial: 0.7}), world(2, **{dial: 0.7})
    assert a.world_id == b.world_id
    assert np.array_equal(true_yield(a.params, POOL), true_yield(b.params, POOL))
    ma, mb = a.measure(DESIGNS.head(50), 3), b.measure(DESIGNS.head(50), 3)
    assert np.array_equal(ma.status, mb.status)
    assert np.allclose(ma.value, mb.value, equal_nan=True)
    zero, plain = world(2, **{dial: 0.0}), world(2)
    assert zero.world_id == plain.world_id and zero.params is not None
    assert np.array_equal(true_yield(zero.params, POOL), true_yield(plain.params, POOL))
    m0, mp = zero.measure(DESIGNS.head(50), 1), plain.measure(DESIGNS.head(50), 1)
    assert np.allclose(m0.value, mp.value, equal_nan=True)  # dial 0: measurement unchanged
    assert world(2, **{dial: 0.7}).world_id != plain.world_id


def test_noise_blurs_measurements_and_leaves_the_truth() -> None:
    rhos, fails = {0.0: [], 1.0: []}, {0.0: [], 1.0: []}
    for s in SEEDS:
        for v in rhos:
            w = world(s, noise=v) if v else world(s)
            y = true_yield(w.params, POOL)
            obs = w.measure(DESIGNS, 0)
            ok = obs.status == OK
            rhos[v].append(spearmanr(obs.value[ok], y[ok]).statistic)
            fails[v].append(1 - ok.mean())
            if v:
                assert np.array_equal(y, true_yield(world(s).params, POOL))  # truth unchanged
                assert np.nanmax(obs.value) <= 70.0 + 1e-9  # detector ceiling at dial 1
    assert np.mean(rhos[1.0]) < np.mean(rhos[0.0]) - 0.05
    assert np.mean(fails[1.0]) > np.mean(fails[0.0])
    w = world(1, noise=1.0)  # drift and round offsets: the same design reads differently by round
    reads = [w.measure(DESIGNS.iloc[[100]], r).value[0] for r in range(6)]
    assert np.nanstd(reads) > 0


def test_roughness_adds_local_optima_without_enlarging_the_top() -> None:
    cat = [c for c in DESIGNS.columns if DESIGNS[c].dtype == object]
    g = candidate_graph(DESIGNS, cat, [c for c in DESIGNS.columns if c not in cat])
    optima0, optima1 = [], []
    for s in SEEDS:
        w0, w1 = world(s), world(s, roughness=1.0)
        optima0.append(len(local_optima(true_yield(w0.params, POOL), g)))
        optima1.append(len(local_optima(true_yield(w1.params, POOL), g)))
        assert near_best(w1.params, POOL) <= near_best(w0.params, POOL)
        assert mechanistic_share(w1.params, POOL) < mechanistic_share(w0.params, POOL)
    assert np.mean(optima1) > 2 * np.mean(optima0)


def test_a_calibrated_world_pushed_below_the_floor_is_rejected_not_capped() -> None:
    """PI, D-090: a dial means the same in every world, so a calibrated world (a posterior draw)
    whose mechanistic share the roughness dial pushes below the 0.5 floor is rejected, not
    capped; prior worlds are not checked. Prior parameters with draw index 0 stand in for a
    posterior draw here. Seed 6: share 0.98 at dial 0, 0.47 at roughness 1; seed 3 stays above."""
    from gymlab.worlds.dials import descriptor_share
    from gymlab.worlds.sampler import MECHANISTIC_FLOOR, WorldRejected

    p6, p3 = sample_prior_params(CFG, ENC, 6), sample_prior_params(CFG, ENC, 3)
    core = make_world(CFG, p6, ENC, draw_index=0, seed=6)
    assert descriptor_share(core.params, POOL) >= MECHANISTIC_FLOOR
    with pytest.raises(WorldRejected, match="below the floor"):
        make_world(CFG, p6, ENC, draw_index=0, seed=6, dials={"roughness": 1.0})
    prior = make_world(CFG, p6, ENC, draw_index=-1, seed=6, dials={"roughness": 1.0})
    assert descriptor_share(prior.params, POOL) < MECHANISTIC_FLOOR  # a prior world: no check
    kept = make_world(CFG, p3, ENC, draw_index=0, seed=3, dials={"roughness": 1.0})
    assert descriptor_share(kept.params, POOL) >= MECHANISTIC_FLOOR


def test_alignment_flips_trends_and_hides_names_above_half() -> None:
    w0, w = world(3), world(3, alignment=1.0)
    b0, b1 = np.asarray(w0.params.lfer.beta), np.asarray(w.params.lfer.beta)
    assert not np.allclose(b0, b1)
    assert not w0.name_map() and not world(3, alignment=0.5).name_map()
    names = w.name_map()
    assert set(names) == {"ligand", "base", "solvent"}
    card_levels = {f.name: f.levels for f in w.card.factors}
    assert "BrettPhos" not in card_levels["ligand"]
    assert sorted(card_levels["ligand"]) == sorted(names["ligand"].values())
    for s in SEEDS:  # D-068: flipping trends moves the top; it must not widen it
        a = world(s, alignment=1.0)
        assert near_best(a.params, POOL) <= near_best(world(s).params, POOL)


def test_hidden_phenomenon_is_recorded_moves_the_top_and_does_not_widen_it() -> None:
    for s in SEEDS:
        w0, w = world(s), world(s, hidden=1.0)
        assert w.layers and w.layers[0]["operator"] == "parallel_pathway"
        assert "parallel" not in str(w.card.to_json())  # the card never mentions it
        y0, y = true_yield(w0.params, POOL), true_yield(w.params, POOL)
        assert not np.allclose(y0, y)
        assert near_best(w.params, POOL) <= near_best(w0.params, POOL)


def test_hidden_names_round_trip_through_an_episode(tmp_path: Path) -> None:
    """Above alignment 0.5 the agent names levels by their anonymous IDs; the runner measures
    and scores the real designs and never shows a real name in the record."""
    from gymlab.episode import runner

    store = runner.Store(tmp_path / "e.db")
    ep = store.create("shields_direct_arylation", {"alignment": 1.0})
    card = runner.public_card(ep)
    lv = {f["name"]: f["levels"] for f in card["factors"]}
    assert all("-" in x for x in lv["ligand"])  # anonymous IDs only
    design = {f: lv[f][0] for f in ("ligand", "base", "solvent", "concentration", "temperature")}
    rec = runner.play_round(ep, [design])
    assert rec["observations"][0]["status"] in ("ok", "< LOD", "failed")
    shown = runner.public_record(ep)["rounds"][0]["designs"][0]
    assert shown["ligand"] == lv["ligand"][0]  # the record speaks the card's language
    with pytest.raises(runner.EpisodeError, match="not an allowed level"):
        runner.play_round(ep, [{**design, "ligand": "BrettPhos"}])  # real names are refused
    score = runner.finish(ep)
    assert score["n"] == 1
    runner._world.cache_clear()
