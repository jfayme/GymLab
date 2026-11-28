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

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")
# the table of the configuration's catalogue version (v1 for model version 3, D-077)
KRAKEN = pytest.mark.skipif(not lookup.phosphine_path(CFG.catalogue).exists(),
                            reason="kraken table not built")  # fmt: skip


def setup() -> tuple:  # type: ignore[type-arg]
    from gymlab.worlds.ligands import catalogue

    enc = shields_encoder(CFG)
    return enc, catalogue(CFG)


@KRAKEN
def test_the_catalogue_places_every_kraken_phosphine() -> None:
    _, cat = setup()
    assert cat.factor == "ligand" and cat.descriptors == tuple(CFG.factors["ligand"].descriptors)
    assert len(cat.descriptors) == 20  # version 3: the representatives (catalogue v1, D-075)
    assert len(cat.z) == 1558 and len(cat.original) == 12
    assert all(cat.inside[e] for e in cat.original.values())  # the region holds its own ligands
    # 20 descriptors, 12 ligands: the two-gate domain (D-086), inside the range box (D-077)
    ref = cat.z.loc[list(cat.original.values())]
    box = ((cat.z >= ref.min()) & (cat.z <= ref.max())).all(axis=1)
    assert not (cat.inside & ~box).any()
    new = [e for e in cat.z.index if cat.inside[e] and e not in cat.original.values()]
    assert len(new) == 80  # 1,558 kraken phosphines: 80 new ligands in the domain
    assert cat.distance is not None and cat.distance[new].max() <= 2.25 + 1e-9
    # the extended test set's ligands are never offered (P1.9)
    from gymlab.validate.extended import NEW_LIGANDS
    from gymlab.worlds.ligands import TEST_LIGANDS

    assert set(TEST_LIGANDS) == set(NEW_LIGANDS.values())
    assert not any(cat.inside[e] for e in TEST_LIGANDS)
    assert cat.name_of(cat.original["BrettPhos"]) == "BrettPhos"
    other = next(e for e in cat.z.index if e not in cat.original.values())
    assert cat.name_of(other) == other


def test_the_domain_needs_the_range_closeness_and_the_plane() -> None:
    """D-086: inside the references' range, as close to one as they are to each other, and not
    off the plane of their leading components; the limits come from the references alone."""
    from gymlab.worlds.ligands import domain

    rng = np.random.default_rng(0)
    ref = rng.normal(0.0, 1.0, size=(12, 20))
    near = 0.9 * ref[3] + 0.1 * ref.mean(0)  # beside a reference ligand, inside the box
    # a corner of the box: inside every range, far from every reference (the empty corner)
    far_in_box = np.where(np.arange(20) % 2 == 0, ref.min(0), ref.max(0))
    out = ref[3].copy()
    out[0] = ref[:, 0].max() + 1.0  # one descriptor beyond the range
    d = domain(np.stack([near, far_in_box, out]), ref)
    assert d["inside"].tolist() == [True, False, False]
    assert d["outside"].tolist()[2] == 1 and d["distance"][0] < d["distance_max"]


def test_inside_is_the_hull_when_it_has_volume_and_the_range_otherwise() -> None:
    """D-077: with more reference ligands than descriptors, the convex hull (version 2's two
    descriptors); with as many descriptors as ligands or more, the hull is flat, and inside means
    within the reference range on every descriptor."""
    from gymlab.worlds.ligands import inside_hull

    tri = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    pts = np.array([[0.2, 0.2], [0.9, 0.9], [-0.1, 0.5]])
    assert inside_hull(pts, tri).tolist() == [True, False, False]  # [0.9, 0.9] is in the box
    ref = np.random.default_rng(0).normal(size=(4, 6))  # 6 descriptors, 4 ligands
    mid = (ref.min(axis=0) + ref.max(axis=0)) / 2
    out = mid.copy()
    out[5] = ref[:, 5].max() + 0.1
    assert inside_hull(np.stack([mid, out, ref[2]]), ref).tolist() == [True, False, True]
    assert inside_hull(np.array([[0.5], [2.0]]), np.array([[0.0], [1.0]])).tolist() == [True, False]


@KRAKEN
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


@KRAKEN
def test_ligand_sets_are_checked() -> None:
    from gymlab.worlds.ligands import check_entries

    _, cat = setup()
    e = list(cat.original.values())
    assert check_entries(cat, e[:2]) == e[:2]
    for bad, msg in (([e[0]], "choose"), ([*e[:2], e[0]], "twice"), ([*e[:1], "kraken:x"], "not"),
                     ([*cat.z.index[:17]], "choose")):  # fmt: skip
        with pytest.raises(ValueError, match=msg):
            check_entries(cat, bad)
