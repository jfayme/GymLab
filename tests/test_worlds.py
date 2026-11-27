"""Worlds (P1.3): seeded worlds are identical; measurement, card and truth behave as specified."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gymlab.config import load_config
from gymlab.worlds.design import DesignEncoder, candidate_pool, synthetic_z_tables
from gymlab.worlds.measurement import FAILED, LOD, OK, measure
from gymlab.worlds.params import NoiseParams
from gymlab.worlds.sampler import make_world, sample_prior_params
from gymlab.worlds.truth import true_yield, truth

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")
ENC = DesignEncoder(CFG, synthetic_z_tables(CFG, seed=3))
POOL = candidate_pool(CFG)


def _world(seed: int, dials: dict[str, float] | None = None):  # type: ignore[no-untyped-def]
    return make_world(CFG, sample_prior_params(CFG, ENC, seed), ENC, draw_index=0, seed=seed,
                      dials=dials)  # fmt: skip


def test_candidate_pool_is_the_full_grid() -> None:
    assert len(POOL) == 12 * 4 * 4 * 3 * 3
    assert not POOL.duplicated().any()


def test_seeded_worlds_are_identical() -> None:
    a, b = _world(11), _world(11)
    assert a.world_id == b.world_id
    assert np.array_equal(np.asarray(a.params.lfer.beta), np.asarray(b.params.lfer.beta))
    assert np.array_equal(truth(a, POOL), truth(b, POOL))
    oa, ob = a.measure(POOL.iloc[:50], round_index=3), b.measure(POOL.iloc[:50], round_index=3)
    assert np.array_equal(oa.status, ob.status)
    assert np.allclose(oa.value, ob.value, equal_nan=True)


def test_different_seeds_or_dials_give_different_worlds() -> None:
    assert _world(11).world_id != _world(12).world_id
    assert _world(11).world_id != _world(11, dials={"sparsity": 0.5}).world_id
    assert not np.array_equal(truth(_world(11), POOL), truth(_world(12), POOL))


def test_rounds_draw_fresh_noise() -> None:
    w = _world(5)
    first = w.measure(POOL.iloc[:200], 0).value
    second = w.measure(POOL.iloc[:200], 1).value
    both = ~np.isnan(first) & ~np.isnan(second)
    assert both.sum() > 0 and not np.allclose(first[both], second[both])


def test_truth_is_a_yield_and_follows_the_reduced_form() -> None:
    w = _world(7)
    y = truth(w, POOL)
    assert y.shape == (len(POOL),) and np.all((y >= 0) & (y <= 100))
    assert np.array_equal(y, true_yield(w.params, ENC.encode(POOL)))


def test_signed_coefficients_respect_the_configuration() -> None:
    names = ENC.descriptor_names
    lit = CFG.with_literature()  # version 2 signs nothing; the literature variant signs four
    assert len(lit.signs) == 4
    for seed in range(5):
        beta = np.asarray(sample_prior_params(lit, ENC, seed).lfer.beta)
        for key, s in lit.signs.items():
            proc, ref = key.split(":")
            value = beta[["cat", "side", "dec"].index(proc), names.index(ref)]
            assert value * (1 if s.sign == "+" else -1) >= 0


def test_measurement_statuses() -> None:
    rng = np.random.default_rng(0)
    mu = np.r_[np.zeros(2000), np.full(2000, 50.0)]
    obs = measure(mu, NoiseParams(sigma_abs=0.5, sigma_rel=0.02, lod=1.0, p_fail=0.02), rng)
    assert set(np.unique(obs.status)) == {OK, LOD, FAILED}
    assert np.all(np.isnan(obs.value[obs.status != OK]))
    ok = obs.status == OK
    assert np.all((obs.value[ok] >= 1.0) & (obs.value[ok] <= 100.0))
    assert abs((obs.status == FAILED).mean() - 0.02) < 0.01
    assert (obs.status[:2000] == LOD).mean() > 0.9  # true zeros are reported below the LOD


def test_card_holds_no_truth() -> None:
    card = json.loads(_world(1).card.to_json())
    # descriptor values are chemistry, not parameters (D-073); their names (hba) are checked
    # against the configuration, and everything else must name no parameter
    desc = card.pop("descriptors")
    allowed = {d for f in CFG.factors.values() for d in (f.descriptors or [])}
    assert {d for lv in desc.values() for v in lv.values() for d in v} <= allowed
    text = json.dumps(card).lower()
    for forbidden in ("alpha", "beta", "theta", "sigma", "truth", "yield_true", "gamma"):
        assert forbidden not in text
    ligand = next(f for f in card["factors"] if f["name"] == "ligand")
    assert len(ligand["levels"]) == 12
    assert card["batch_size"] == 5 and card["budget"] == 50


def test_encoder_rejects_levels_outside_the_card() -> None:
    bad = POOL.iloc[:1].copy()
    bad["ligand"] = "Unknown-Phos"
    with pytest.raises(ValueError, match="not allowed"):
        ENC.encode(bad)


@pytest.mark.data
def test_real_shields_encoder() -> None:
    from gymlab.descriptors.lookup import phosphine_path
    from gymlab.worlds.sampler import prior_world

    if not phosphine_path(CFG.catalogue).exists():  # v1 for model version 3 (D-077)
        pytest.skip("phosphine table not built")
    w = prior_world(CFG, seed=2)
    y = truth(w, POOL)
    assert np.all(np.isfinite(y)) and len(pd.unique(np.round(y, 6))) > 100
