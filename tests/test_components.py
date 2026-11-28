"""New solvents and bases in a world (PI, D-093): eligibility, the hull and the swap."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gymlab.config import load_config
from gymlab.worlds import components as comp
from gymlab.worlds.design import DesignEncoder, candidate_pool, synthetic_z_tables
from gymlab.worlds.sampler import make_world, sample_prior_params
from gymlab.worlds.truth import true_yield

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")
ENC = DesignEncoder(CFG, synthetic_z_tables(CFG, seed=3))
SOLVENTS = pytest.mark.skipif(not (comp.LAPKIN.exists() and comp.SOLVENT_SMILES.exists()),
                              reason="Lapkin workbook or solvent SMILES not here")  # fmt: skip


def test_solvent_rules_keep_the_mechanism() -> None:
    """D-093: aprotic, C/H/N/O/F, nitrogen only as nitrile or amide, no C=C, aldehyde or
    1,3-dicarbonyl. The four Shields solvents pass."""
    pytest.importorskip("rdkit")
    for ok in ("CC(=O)N(C)C", "CCCC#N", "Cc1ccc(C)cc1", "CCCCOC(C)=O",  # the Shields four
               "CN1CCCC1=O", "CN(C)C(=O)N(C)C", "COc1ccccc1", "FC(F)(F)c1ccccc1"):  # fmt: skip
        assert comp.solvent_problems(ok) == [], ok
    bad = {"c1ccncc1": "nitrogen", "CCCCNCCCC": "N-H", "Clc1ccccc1": "Cl",
           "C1=CCCC=CCC1": "C=C", "O=Cc1ccccc1": "aldehyde", "CC(=O)CC(C)=O": "dicarbonyl",
           "CS(C)=O": "S", "O=[N+]([O-])c1ccccc1": "nitrogen", "CCO": "O-H",
           "": "structure"}  # fmt: skip
    for smiles, why in bad.items():
        assert any(why in p for p in comp.solvent_problems(smiles)), smiles


def test_bases_are_alkali_alkanoates_with_the_shields_basicity() -> None:
    """D-093: four alkanoates with Li to Cs, in the model's base descriptors; inside the
    Shields hull are the Rb salts and K and Cs with propanoate or isobutyrate."""
    cat = comp.base_catalogue(CFG)
    assert len(cat.z) == 20 and list(cat.z.columns) == ["anion_volume", "cation_radius"]
    assert set(cat.original) == {"KOAc", "KOPiv", "CsOAc", "CsOPiv"}
    inside = {n for n in cat.z.index if cat.inside[n]} - set(cat.original)
    assert inside == {"RbOAc", "RbOPiv", "KO2CEt", "RbO2CEt", "CsO2CEt", "KO2CiPr", "RbO2CiPr",
                      "CsO2CiPr"}  # fmt: skip
    assert not any(cat.inside[n] for n in cat.z.index if n.startswith(("Li", "Na")))
    assert cat.info["pka_water"].between(4.76, 5.03).all()  # the Shields bases' range
    # D-094: the pool is one substitution from a Shields base, the cation or the anion
    assert set(cat.pool) == {"RbOAc", "RbOPiv", "KO2CEt", "CsO2CEt", "KO2CiPr", "CsO2CiPr"}
    assert 4 <= len(cat.pool) <= 10 and all(cat.inside[n] for n in cat.pool)


def test_a_base_swap_keeps_kept_levels_and_draws_new_ones() -> None:
    """D-093: kept bases keep their own and pair corrections; new ones draw theirs at the
    world's scale, the same draw every time; the world builds and gives yields."""
    params = sample_prior_params(CFG, ENC, 5)
    names = ["KOAc", "RbOAc", "CsOPiv", "KO2CEt"]
    cfg, enc, p = comp.component_world(CFG, ENC, params, "base", names, seed=5)
    assert cfg.factors["base"].levels == names
    assert np.allclose(enc.z_tables["base"].loc["KOAc"], ENC.z_tables["base"].loc["KOAc"])
    cat = comp.base_catalogue(CFG)
    assert np.allclose(enc.z_tables["base"].loc["RbOAc"], cat.z.loc["RbOAc"])
    old = params.level_effects["base"]
    new = p.level_effects["base"]
    assert np.array_equal(new[0], old[0]) and np.array_equal(new[2], old[3])  # KOAc, CsOPiv
    assert not np.allclose(new[1], 0.0) or np.allclose(old, 0.0)
    _, _, again = comp.component_world(CFG, ENC, params, "base", names, seed=5)
    assert np.array_equal(again.level_effects["base"], new)
    for (a, b), eff in p.pair_effects.items():
        if "base" in (a, b):
            m = eff if a == "base" else np.swapaxes(eff, 0, 1)
            m0 = params.pair_effects[(a, b)]
            m0 = m0 if a == "base" else np.swapaxes(m0, 0, 1)
            assert m.shape[0] == 4 and np.array_equal(m[0], m0[0])
    designs = candidate_pool(cfg)
    y = true_yield(make_world(cfg, p, enc, draw_index=-1, seed=5).params, enc.encode(designs))
    assert np.isfinite(y).all() and len(y) == len(designs)
    with pytest.raises(ValueError, match="not in the base catalogue"):
        comp.component_world(CFG, ENC, params, "base", ["KOAc", "CsF"], seed=5)
    with pytest.raises(ValueError, match="twice"):
        comp.component_world(CFG, ENC, params, "base", ["KOAc", "KOAc"], seed=5)
    for away in ("RbO2CEt", "LiOAc"):  # inside but two substitutions away; outside the hull
        with pytest.raises(ValueError, match="outside the base pool"):
            comp.component_world(CFG, ENC, params, "base", ["KOAc", away], seed=5)


@SOLVENTS
def test_the_solvent_catalogue_and_a_solvent_swap() -> None:
    cat = comp.solvent_catalogue(CFG)
    assert set(cat.original) == {"BuOAc", "p-Xylene", "BuCN", "DMAc"}
    assert all(cat.eligible[e] and cat.inside[e] for e in cat.original.values())
    new_ok = [n for n in cat.z.index if cat.eligible[n] and n not in cat.original.values()]
    assert len(new_ok) == 78 and sum(bool(cat.inside[n]) for n in new_ok) == 36
    assert not cat.eligible["2,4-pentanedione"]
    assert all(comp.solvent_problems(cat.info.loc[n, "smiles"]) == [] for n in new_ok)
    # D-094: the two closest new solvents of each Shields solvent that has any inside the hull
    assert cat.pool == ("benzyl acetate", "cyclohexyl acetate", "1,3,5-trimethylbenzene",
                        "1,2,3,4-tetramethylbenzene", "2-methylbenzonitrile",
                        "cyclohexanone")  # fmt: skip
    assert all(cat.inside[n] and cat.eligible[n] and cat.distance[n] < 0.5 for n in cat.pool)
    params = sample_prior_params(CFG, ENC, 6)
    with pytest.raises(ValueError, match="outside the solvent pool"):
        comp.component_world(CFG, ENC, params, "solvent", ["BuOAc", "methoxybenzene"], seed=6)
    names = ["BuOAc", "DMAc", "benzyl acetate", "1,3,5-trimethylbenzene"]
    cfg, _, p = comp.component_world(CFG, ENC, params, "solvent", names, seed=6)
    assert cfg.factors["solvent"].levels == names and p.level_effects["solvent"].shape[0] == 4
    with pytest.raises(ValueError, match="change the mechanism"):
        comp.component_world(CFG, ENC, params, "solvent", ["BuOAc", "2,4-pentanedione"], seed=6)
