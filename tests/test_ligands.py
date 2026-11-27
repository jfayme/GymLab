"""Kraken ligands in a world (D-070): swapping ligands keeps everything else of the world."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gymlab.config import load_config
from gymlab.descriptors import lookup
from gymlab.worlds.design import candidate_pool
from gymlab.worlds.sampler import make_world, sample_prior_params, shields_encoder
from gymlab.worlds.truth import true_yield

pytestmark = pytest.mark.skipif(not lookup.PHOSPHINES.exists(), reason="kraken table not built")

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")


def setup() -> tuple:  # type: ignore[type-arg]
    from gymlab.worlds.ligands import catalogue

    enc = shields_encoder(CFG)
    return enc, catalogue(CFG)


def test_the_catalogue_places_every_kraken_phosphine() -> None:
    _, cat = setup()
    assert cat.factor == "ligand" and cat.descriptors == ("vbur_min", "vmin")
    assert len(cat.z) == 1558 and len(cat.original) == 12
    assert all(cat.inside[e] for e in cat.original.values())  # the hull holds its own vertices
    assert 0.3 < cat.inside.mean() < 0.7  # about half of kraken (D-069)
    assert cat.name_of(cat.original["BrettPhos"]) == "BrettPhos"
    other = next(e for e in cat.z.index if e not in cat.original.values())
    assert cat.name_of(other) == other


def test_swapping_ligands_keeps_the_rest_of_the_world() -> None:
    from gymlab.worlds.ligands import ligand_world

    enc, cat = setup()
    p = sample_prior_params(CFG, enc, 7)
    assert set(p.residual_tau) == {"ligand", "base", "solvent", "ligand×base"}
    orig = list(cat.original.values())
    cfg0, enc0, p0 = ligand_world(CFG, enc, p, orig, 7)  # the same 12: the same world
    w, w0 = make_world(CFG, p, enc, -1, 7), make_world(cfg0, p0, enc0, -1, 7)
    assert w.world_id == w0.world_id
    assert np.array_equal(true_yield(p, enc.encode(candidate_pool(CFG))),
                          true_yield(p0, enc0.encode(candidate_pool(cfg0))))  # fmt: skip
    new = [e for e in cat.z.index if e not in orig][:40:7]  # six kraken phosphines
    cfg1, enc1, p1 = ligand_world(CFG, enc, p, orig[:6] + new, 7)
    assert cfg1.factors["ligand"].levels[6:] == new
    assert make_world(cfg1, p1, enc1, -1, 7).world_id != w.world_id
    # kept ligands keep their residuals, with every base
    assert np.array_equal(p1.level_effects["ligand"][:6], p.level_effects["ligand"][:6])
    assert np.array_equal(p1.pair_effects[("ligand", "base")][:6],
                          p.pair_effects[("ligand", "base")][:6])  # fmt: skip
    # a new ligand draws its own residual, the same whatever set it joins
    _, _, p2 = ligand_world(CFG, enc, p, [new[3], orig[0]], 7)
    assert np.array_equal(p2.level_effects["ligand"][0], p1.level_effects["ligand"][9])
    assert np.array_equal(p2.pair_effects[("ligand", "base")][0],
                          p1.pair_effects[("ligand", "base")][9])  # fmt: skip
    assert np.any(p1.level_effects["ligand"][6:] != 0)
    # dials apply on top
    y = true_yield(make_world(cfg1, p1, enc1, -1, 7, dials={"roughness": 0.5}).params,
                   enc1.encode(candidate_pool(cfg1)))  # fmt: skip
    assert y.shape == (12 * 4 * 4 * 3 * 3,) and np.all(np.isfinite(y))


def test_ligand_sets_are_checked() -> None:
    from gymlab.worlds.ligands import check_entries

    _, cat = setup()
    e = list(cat.original.values())
    assert check_entries(cat, e[:2]) == e[:2]
    for bad, msg in (([e[0]], "choose"), ([*e[:2], e[0]], "twice"), ([*e[:1], "kraken:x"], "not"),
                     ([*cat.z.index[:17]], "choose")):  # fmt: skip
        with pytest.raises(ValueError, match=msg):
            check_entries(cat, bad)
