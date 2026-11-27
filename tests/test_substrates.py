"""The substrate dial (D-072): real analogues, invented effects, labelled and seeded."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gymlab.config import load_config
from gymlab.worlds.design import candidate_pool
from gymlab.worlds.dials import KNOWN, near_best
from gymlab.worlds.sampler import DesignEncoder, make_world, sample_prior_params
from gymlab.worlds.substrates import (
    BAND,
    MIN_CHOICES,
    library,
    spec,
    target_similarity,
)
from gymlab.worlds.truth import true_yield

ROOT = Path(__file__).resolve().parents[1]
CHEM = "shields_direct_arylation"
CFG = load_config(ROOT / "configs" / "chemistry" / f"{CHEM}.yaml")


def enc() -> DesignEncoder:
    from gymlab.worlds.design import synthetic_z_tables

    return DesignEncoder(CFG, synthetic_z_tables(CFG, seed=3))


ENC = enc()
POOL = ENC.encode(candidate_pool(CFG))


def world(seed: int, **dials: float):  # type: ignore[no-untyped-def]
    return make_world(CFG, sample_prior_params(CFG, ENC, seed), ENC, draw_index=-1, seed=seed,
                      dials=dials)  # fmt: skip


def test_the_library_holds_the_originals_and_valid_analogues() -> None:
    rdkit = pytest.importorskip("rdkit")
    from rdkit import Chem

    assert rdkit is not None
    sp, lib = spec(CHEM), library(CHEM)
    for role, r in sp["roles"].items():
        rows = lib[lib["role"] == role]
        orig = rows[rows["similarity"] >= 1.0]
        assert len(orig) == 1
        assert Chem.CanonSmiles(orig.iloc[0]["smiles"]) == Chem.CanonSmiles(r["original"])
        assert len(rows) > 100 and rows["similarity"].between(0, 1).all()
        req = Chem.MolFromSmarts(r["require"])
        forbid = [Chem.MolFromSmarts(f) for f in r["forbid"]]
        for smi in rows["smiles"].sample(60, random_state=1):  # a sample keeps the test fast
            m = Chem.MolFromSmiles(smi)
            assert len(m.GetSubstructMatches(req)) == 1, smi
            assert not any(m.HasSubstructMatch(f) for f in forbid), smi


def test_the_dial_swaps_in_analogues_with_a_recorded_invented_layer() -> None:
    assert "substrate" in KNOWN
    w0 = world(4)
    assert not w0.layers and w0.card.fixed["limiting_reagent"] == "1-bromo-2-fluorobenzene"
    for v in (0.25, 1.0):
        w, again = world(4, substrate=v), world(4, substrate=v)
        assert w.world_id == again.world_id != w0.world_id
        layer = w.layers[0]
        assert layer["operator"] == "substrate_analogues" and layer["invented"] is True
        for role, x in layer["substrates"].items():
            rows = library(CHEM)
            rows = rows[(rows["role"] == role) & (rows["similarity"] < 1.0)]
            gap = (rows["similarity"] - target_similarity(v)).abs().sort_values()
            assert abs(x["similarity"] - target_similarity(v)) <= max(
                BAND, gap.iloc[MIN_CHOICES - 1]
            )
        card = w.card.fixed
        assert card["limiting_reagent"] == layer["substrates"]["aryl_bromide"]["smiles"]
        assert card["coupling_partner"] == layer["substrates"]["heteroarene"]["smiles"]
        assert "slopes" not in w.card.to_json()  # the agent sees the substrates, not the effects
        assert near_best(w.params, POOL) <= near_best(w0.params, POOL)  # keep_top
        assert not np.allclose(true_yield(w.params, POOL), true_yield(w0.params, POOL))
    far = np.mean(
        [
            np.mean(
                [x["similarity"] for x in world(s, substrate=1.0).layers[0]["substrates"].values()]
            )
            for s in range(5)
        ]
    )
    close = np.mean(
        [
            np.mean(
                [x["similarity"] for x in world(s, substrate=0.25).layers[0]["substrates"].values()]
            )
            for s in range(5)
        ]
    )
    assert far < close


def test_the_coupling_makes_the_substrate_effect_depend_on_the_ligand() -> None:
    for s in range(12):
        w = world(s, substrate=1.0)
        sub = w.params.substrate
        if sub is not None and abs(float(sub.coupling[w.params.process_index("cat")])) > 0.05:
            break
    else:
        pytest.skip("no world with a sizeable coupling among the first 12 seeds")
    from gymlab.worlds.truth import log_rate_constants

    base = log_rate_constants(w.params.__class__(**{**w.params.__dict__, "substrate": None}), POOL)
    shift = log_rate_constants(w.params, POOL) - base
    cat = w.params.process_index("cat")
    assert np.ptp(shift[:, cat]) > 0  # differs between ligands
    # ligand bulk, named in the substrate spec (D-077): kraken's vbur_vbur_min under catalogue v1
    assert sub is not None and sub.coupling_ref == "ligand.vbur_vbur_min"
