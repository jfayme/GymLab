"""The sparsity dial (D-048): rate-space contrast about the most active catalyst system."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from gymlab.config import load_config
from gymlab.worlds.design import DesignEncoder, candidate_pool, synthetic_z_tables
from gymlab.worlds.dials import (
    MAX_SHARE,
    Y_CUT,
    apply_dials,
    apply_sparsity,
    design_part,
    inactive_share,
)
from gymlab.worlds.sampler import make_world, sample_prior_params
from gymlab.worlds.truth import log_rate_constants, true_yield

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")
ENC = DesignEncoder(CFG, synthetic_z_tables(CFG, seed=3))
POOL = ENC.encode(candidate_pool(CFG))
N = len(candidate_pool(CFG))


def test_dial_zero_is_the_calibrated_world() -> None:
    params = sample_prior_params(CFG, ENC, 5)
    w0 = make_world(CFG, params, ENC, draw_index=0, seed=5, dials={"sparsity": 0.0})
    w = make_world(CFG, params, ENC, draw_index=0, seed=5)
    assert w0.dials == {} and w0.world_id == w.world_id and w0.params is params


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_share_rises_with_the_dial_and_reaches_the_target(seed: int) -> None:
    params = sample_prior_params(CFG, ENC, seed)
    base = inactive_share(params, POOL)
    shares = [base]
    for dial in (0.25, 0.5, 1.0):
        out, info = apply_sparsity(params, POOL, dial)
        shares.append(info["inactive_share"])
        if info["s"] < 4.0:  # not capped: bisection lands on the target (one design's width)
            assert abs(info["inactive_share"] - info["target"]) <= 2.0 / N
        assert info["inactive_share"] == inactive_share(out, POOL)
    assert all(b >= a for a, b in pairwise(shares))
    assert shares[-1] <= MAX_SHARE + 2.0 / N


def test_best_system_keeps_its_rate_and_conditions_are_untouched() -> None:
    params = sample_prior_params(CFG, ENC, 7)
    out, info = apply_sparsity(params, POOL, 1.0)
    assert info["s"] > 1.0
    cat = params.process_index("cat")
    u = design_part(params, POOL)
    best = int(np.argmax(u))
    lk0, lk1 = log_rate_constants(params, POOL), log_rate_constants(out, POOL)
    assert abs(lk0[best, cat] - lk1[best, cat]) < 1e-9  # the most active system keeps its rate
    # ln k′_cat is stretched by s about the most active system: Δ ln k′_cat = (s − 1)(u − u_max)
    assert np.allclose(lk1[:, cat] - lk0[:, cat], (info["s"] - 1.0) * (u - u.max()), atol=1e-9)
    # side and deactivation processes, temperature and concentration effects are unchanged
    others = [j for j in range(len(params.processes)) if j != cat]
    assert np.allclose(lk0[:, others], lk1[:, others], atol=1e-12)
    assert np.array_equal(np.asarray(params.lfer.energy), np.asarray(out.lfer.energy))
    assert np.array_equal(np.asarray(params.lfer.order), np.asarray(out.lfer.order))


def test_the_optimum_stays_high_and_inactive_designs_get_more_common() -> None:
    params = sample_prior_params(CFG, ENC, 9)
    out, _ = apply_sparsity(params, POOL, 1.0)
    y0, y1 = true_yield(params, POOL), true_yield(out, POOL)
    assert np.mean(y1 < Y_CUT) > np.mean(y0 < Y_CUT)
    # u ≤ u_max and s ≥ 1, so stretching never raises ln k′_cat anywhere
    cat = params.process_index("cat")
    lk0, lk1 = log_rate_constants(params, POOL), log_rate_constants(out, POOL)
    assert np.all(lk1[:, cat] <= lk0[:, cat] + 1e-9)
    assert y1.max() >= 0.5 * y0.max()  # a good region survives for the agent to find


def test_unknown_or_out_of_range_dials_are_rejected() -> None:
    params = sample_prior_params(CFG, ENC, 1)
    with pytest.raises(ValueError, match="unknown dials"):
        apply_dials(params, POOL, {"colour": 0.3})
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        apply_dials(params, POOL, {"roughness": 2.0})
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        apply_sparsity(params, POOL, 1.5)


def test_dialled_worlds_are_reproducible_and_have_their_own_identity() -> None:
    params = sample_prior_params(CFG, ENC, 4)
    a = make_world(CFG, params, ENC, draw_index=0, seed=4, dials={"sparsity": 0.5})
    b = make_world(CFG, params, ENC, draw_index=0, seed=4, dials={"sparsity": 0.5})
    c = make_world(CFG, params, ENC, draw_index=0, seed=4)
    assert a.world_id == b.world_id != c.world_id
    assert np.array_equal(true_yield(a.params, POOL), true_yield(b.params, POOL))


def test_episode_dials_are_checked_stored_and_applied(tmp_path: Path) -> None:
    from gymlab.episode.runner import EpisodeError, Store, check_dials

    assert check_dials(None) == {} and check_dials({"sparsity": "0"}) == {}
    assert check_dials({"sparsity": "0.5"}) == {"sparsity": 0.5}
    assert check_dials({"noise": 0.1, "roughness": 1}) == {"noise": 0.1, "roughness": 1.0}
    for bad in ({"colour": 0.1}, {"sparsity": 2}, {"sparsity": "lots"}, ["sparsity"]):
        with pytest.raises(EpisodeError):
            check_dials(bad)
    store = Store(tmp_path / "e.db")
    ep = store.create("shields_direct_arylation", {"sparsity": 1})
    assert store.load(ep.id).dials == {"sparsity": 1.0}
