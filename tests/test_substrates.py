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
        # PI: 40 to 80 analogues per role (D-088), plus the original
        assert 40 <= len(rows) - 1 <= 80 and rows["similarity"].between(0, 1).all()
        assert rows[["electronic", "steric", "z_electronic", "z_steric"]].notna().all().all()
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
        assert "no substrate effect comes from experimental data" in layer["basis"]  # D-089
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


def _site(smi: str, smarts: str, k: int = 0) -> tuple[object, int]:
    from rdkit import Chem

    m = Chem.MolFromSmiles(smi)
    return m, m.GetSubstructMatch(Chem.MolFromSmarts(smarts))[k]


def test_hammett_constants_follow_the_position_on_the_ring() -> None:
    """D-088: σm at meta, σp at para and ortho, summed; a resonance donor (OMe) is a donor."""
    pytest.importorskip("rdkit")
    from gymlab.worlds.substrates import hammett_sum, hammett_table

    table = hammett_table(spec(CHEM))

    def s(smi: str) -> float:
        return hammett_sum(*_site(smi, "[c]-[Br]"), table)

    assert s("Brc1ccc(C#N)cc1") == pytest.approx(0.66)  # para: σp
    assert s("Brc1cccc(C#N)c1") == pytest.approx(0.56)  # meta: σm
    assert s("Brc1ccccc1C#N") == pytest.approx(0.66)  # ortho: σp
    assert s("COc1ccc(Br)cc1") == pytest.approx(-0.27)
    assert s("COc1ccc(Br)cc1") < s("CCc1ccc(Br)cc1") < s("Brc1ccc(C(F)(F)F)cc1")
    assert s("Brc1ccccc1F") == pytest.approx(0.06)  # the original
    # the imidazole's C5: the N1 methyl and the C4 nitrile are both next to it (σp)
    het = hammett_sum(*_site("Cn1cnc(C#N)c1", "[CX4]-n1:c:n:c:[cH:1]:1", 5), table)
    assert het == pytest.approx(-0.17 + 0.66)


def test_ortho_bulk_counts_ring_substituents() -> None:
    """D-088: a cyclopropyl next to the reacting atom counts (the old count gave it zero)."""
    pytest.importorskip("rdkit")
    from gymlab.worlds.substrates import ortho_bulk

    def b(smi: str) -> float:
        return ortho_bulk(*_site(smi, "[c]-[Br]"))

    assert b("Brc1ccccc1F") == 1.0
    assert b("Fc1cccc(C2CC2)c1Br") == 4.0  # cyclopropyl (3) and fluorine (1)
    assert b("Brc1ccc(C2CC2)cc1") == 0.0  # para is not next to the reacting atom


def test_the_virtual_metal_sees_ortho_bulk() -> None:
    """D-088: %Vbur at a virtual Pd 2.0 Å from the reacting carbon along C-Br (Br excluded), or
    along C5-H on the imidazole (the H excluded); one MMFF conformer stands in for the MLIP."""
    pytest.importorskip("rdkit")
    pytest.importorskip("morfeus")
    import types

    from rdkit import Chem
    from rdkit.Chem import AllChem

    from gymlab.worlds.substrates import _sites, virtual_metal_sterics

    req = Chem.MolFromSmarts("[c:1]-[Br:2]")

    def vbur(smi: str) -> float:
        m = Chem.AddHs(Chem.MolFromSmiles(smi))
        AllChem.EmbedMolecule(m, randomSeed=7)
        AllChem.MMFFOptimizeMolecule(m)
        ens = types.SimpleNamespace(
            numbers=np.array([a.GetAtomicNum() for a in m.GetAtoms()]),
            coords=m.GetConformer().GetPositions()[None],
            boltzmann_weights=lambda t: np.array([1.0]),
        )
        return float(virtual_metal_sterics(ens, *_sites(smi, req, 0, 1))["steric"])

    assert vbur("Brc1ccccc1C(C)(C)C") > vbur("Brc1ccc(C(C)(C)C)cc1") + 5.0
    assert vbur("Brc1ccccc1C1CC1") > vbur("Brc1ccccc1")
    het = "Cn1cnc(C#N)c1"
    site, leaving = _sites(het, Chem.MolFromSmarts("[CX4]-n1:c:n:c:[cH:1]:1"), 5, None)
    mol_h = Chem.AddHs(Chem.MolFromSmiles(het))
    assert mol_h.GetAtomWithIdx(leaving).GetAtomicNum() == 1
    assert mol_h.GetBondBetweenAtoms(site, leaving) is not None


def test_the_library_spreads_over_the_dial_range() -> None:
    """D-088: n analogues over the dial's similarity range, evenly, chosen deterministically."""
    import pandas as pd

    from gymlab.worlds.substrates import select_analogues

    rng = np.random.default_rng(0)
    rows = pd.DataFrame({"smiles": [f"s{i:03d}" for i in range(400)],
                         "similarity": rng.uniform(0.2, 0.75, 400),
                         "electronic": rng.normal(size=400),
                         "bulk": rng.integers(0, 6, 400).astype(float)})  # fmt: skip
    kept = select_analogues(rows, 60)
    assert len(kept) == 60 and kept["similarity"].between(0.30, 0.65).all()
    assert np.histogram(kept["similarity"], bins=np.linspace(0.30, 0.65, 8))[0].min() >= 7
    assert kept.equals(select_analogues(rows, 60))


def test_the_slopes_take_their_signs_from_chemistry() -> None:
    """D-088: electron-poor substrates speed turnover, bulk next to the reacting atom slows it,
    in most worlds but not all (the spreads leave some against intuition)."""
    slopes = [world(s, substrate=1.0).layers[0]["slopes"] for s in range(20)]
    for key, sign in (("aryl_bromide.electronic", 1), ("heteroarene.electronic", 1),
                      ("aryl_bromide.steric", -1), ("heteroarene.steric", -1)):  # fmt: skip
        agree = np.mean([np.sign(s[key]) == sign for s in slopes])
        assert agree >= 0.6, (key, agree)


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


def test_per_role_substrate_selection_supports_independent_families_and_exact_smiles() -> None:
    """Independent substrate families: swap either alone, mix distances, or pick exact SMILES."""
    from gymlab.worlds.substrates import apply_substrate_roles, parse_substrate_selection

    lib = library(CHEM)
    p0 = sample_prior_params(CFG, ENC, 4)

    # Swap only aryl_bromide: heteroarene stays original, card overrides only limiting_reagent
    p_ar, layer_ar = apply_substrate_roles(p0, POOL, {"aryl_bromide": 0.4}, 4, CFG)
    assert layer_ar["operator"] == "substrate_analogues"
    assert layer_ar["substrates"]["aryl_bromide"]["similarity"] < 1.0
    assert layer_ar["substrates"]["heteroarene"]["similarity"] == 1.0
    assert set(layer_ar["card"]) == {"limiting_reagent"}
    assert layer_ar["role_dials"] == {"aryl_bromide": 0.4, "heteroarene": 0.0}
    assert near_best(p_ar, POOL) <= near_best(p0, POOL)

    # Swap only heteroarene: aryl_bromide stays original Shields, steric coupling is zero
    p_het, layer_het = apply_substrate_roles(p0, POOL, {"heteroarene": 0.8}, 4, CFG)
    assert layer_het["substrates"]["aryl_bromide"]["similarity"] == 1.0
    assert layer_het["substrates"]["heteroarene"]["similarity"] < 1.0
    assert set(layer_het["card"]) == {"coupling_partner"}
    assert p_het.substrate is not None and float(np.max(np.abs(p_het.substrate.coupling))) == 0.0

    # Exact SMILES pair mixing a close aryl bromide with a distant heteroarene
    ar_rows = lib[(lib["role"] == "aryl_bromide") & (lib["similarity"] < 1.0)]
    het_rows = lib[(lib["role"] == "heteroarene") & (lib["similarity"] < 1.0)]
    ar_smi, het_smi = str(ar_rows.iloc[0]["smiles"]), str(het_rows.iloc[-1]["smiles"])
    sel = parse_substrate_selection(CHEM, {"aryl_bromide": ar_smi, "heteroarene": het_smi})
    assert sel == {"aryl_bromide": ar_smi, "heteroarene": het_smi}
    p_both, layer_both = apply_substrate_roles(p0, POOL, sel, 4, CFG)
    assert layer_both["substrates"]["aryl_bromide"]["smiles"] == ar_smi
    assert layer_both["substrates"]["heteroarene"]["smiles"] == het_smi
    assert not np.allclose(true_yield(p_both, POOL), true_yield(p_ar, POOL))

    # Original SMILES and 0.0 resolve to empty (no-op); unknown SMILES or out-of-range floats fail
    orig_rows = lib[(lib["role"] == "aryl_bromide") & (lib["similarity"] >= 1.0)]
    orig_ar = str(orig_rows.iloc[0]["smiles"])
    assert parse_substrate_selection(CHEM, {"aryl_bromide": orig_ar, "heteroarene": "0"}) == {}
    with pytest.raises(ValueError, match="unknown aryl_bromide"):
        parse_substrate_selection(CHEM, {"aryl_bromide": "NOT_IN_LIBRARY"})
    with pytest.raises(ValueError, match="must be in"):
        parse_substrate_selection(CHEM, {"heteroarene": "1.5"})
