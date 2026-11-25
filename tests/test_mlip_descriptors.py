"""MLIP conformer search, kraken-style sterics and the MLIP-to-kraken correction (D-028)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from gymlab.descriptors.conformer import ConformerEnsemble, ConformerGenerator
from gymlab.descriptors.mlip import MLIPSettings, family
from gymlab.descriptors.mlip_correction import fit_correction, select_calibration
from gymlab.descriptors.sterics import (
    PD_DISTANCE,
    conformer_sterics,
    ensemble_descriptors,
    phosphorus_index,
    with_dummy,
)

PPH3 = "c1ccc(P(c2ccccc2)c2ccccc2)cc1"


def _embedded(smiles: str) -> tuple[Any, np.ndarray, np.ndarray]:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    AllChem.MMFFOptimizeMolecule(mol)
    numbers = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
    return mol, numbers, mol.GetConformer().GetPositions()


def test_dummy_pd_is_placed_as_kraken_does() -> None:
    mol, numbers, xyz = _embedded("CP(C)C")
    p, nb = phosphorus_index(mol)
    elements, new = with_dummy(numbers, xyz, p, nb)
    assert elements[0] == 15 and elements[1] == 46
    assert np.isclose(np.linalg.norm(new[1] - new[0]), PD_DISTANCE)
    for c in nb:  # the dummy sits opposite every substituent
        bond = xyz[c] - xyz[p]
        to_pd = new[1] - new[0]
        assert np.dot(bond, to_pd) < 0


def test_pph3_sterics_are_plausible() -> None:
    mol, numbers, xyz = _embedded(PPH3)
    p, nb = phosphorus_index(mol)
    s = conformer_sterics(numbers, xyz, p, nb)
    assert 25 < s["vbur"] / 1.8 < 33  # %Vbur of PPh3 is about 29%
    assert 140 < s["cone_angle"] < 175
    assert s["sterimol_b1"] < s["sterimol_b5"]


@pytest.mark.parametrize("smiles", ["C[P+](C)(C)C", "c1ccccc1P(c1ccccc1)CCP(c1ccccc1)c1ccccc1"])
def test_phosphorus_index_needs_exactly_one_trivalent_p(smiles: str) -> None:
    with pytest.raises(ValueError, match="one trivalent P"):
        phosphorus_index(Chem.AddHs(Chem.MolFromSmiles(smiles)))


class _Restraint:
    """Stand-in for the MLIP: a harmonic restraint to the starting geometry, zero charges."""

    def __init__(self) -> None:
        from ase.calculators.calculator import Calculator, all_changes

        class Calc(Calculator):  # type: ignore[misc]
            implemented_properties: ClassVar[list[str]] = ["energy", "forces", "charges"]

            def calculate(self, atoms: Any = None, properties: Any = ("energy",),
                          system_changes: Any = all_changes) -> None:  # fmt: skip
                super().calculate(atoms, properties, system_changes)
                x = self.atoms.get_positions()
                if not hasattr(self, "x0") or len(self.x0) != len(x):
                    self.x0 = x.copy()
                d = x - self.x0
                self.results = {"energy": float(np.sum(d**2)), "forces": -2 * d,
                                "charges": np.zeros(len(x))}  # fmt: skip

        self.calc = Calc

    def __call__(self, charge: int, spin: int) -> Any:
        return self.calc()


def _generator() -> ConformerGenerator:
    from gymlab.descriptors.conformer import load_conformer_settings

    settings = load_conformer_settings().model_copy(update={"max_conformers": 30})
    return ConformerGenerator(
        settings=settings,
        mlip_settings=MLIPSettings(model="mace-polar-1-l"),
        calculator_factory=_Restraint(),
        model_name="test-restraint",
    )


def test_conformer_pipeline_save_and_load(tmp_path: Path) -> None:
    ens = _generator()("CCCCP(CC)CC")
    assert len(ens) >= 1
    assert np.all(np.diff(ens.energies) >= 0)
    assert ens.model == "test-restraint" and ens.charges is not None
    assert ens.coords.shape == (len(ens), len(ens.numbers), 3)
    path = tmp_path / "e.npz"
    ens.save(path, "CCCCP(CC)CC")
    back = ConformerEnsemble.load(path, "CCCCP(CC)CC", "test-restraint")
    assert back is not None and np.array_equal(back.coords, ens.coords)
    assert ConformerEnsemble.load(path, "CCCCP(CC)CC", "mace-polar-1-l") is None
    assert ConformerEnsemble.load(path, "CP(C)C", "test-restraint") is None
    d = ensemble_descriptors(ens, "CCCCP(CC)CC")
    assert {"vbur_min", "vbur_boltz", "sterimol_b1", "cone_angle", "mlip_charge_p"} <= set(d)
    assert d["vbur_min"] <= d["vbur_boltz"] + 1e-9


def test_fit_correction_recovers_a_linear_map() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(20, 40, 30)
    fit = fit_correction(x, 2.0 + 0.9 * x, "vbur_min", "vbur_min")
    assert np.isclose(fit.slope, 0.9) and np.isclose(fit.intercept, 2.0) and fit.reliable
    noisy = fit_correction(x, rng.normal(size=30), "q", "nbo_p")
    assert not noisy.reliable


def test_calibration_sample_is_stratified_and_seeded() -> None:
    rng = np.random.default_rng(1)
    n = 200
    phos = pd.DataFrame(
        {"smiles": ["CP(C)" + "C" * (1 + i % 5) for i in range(n)],
         "vbur_min": rng.uniform(20, 40, n), "vmin": rng.uniform(-0.07, -0.03, n)},
        index=[f"kraken:{i}" for i in range(n)],
    )  # fmt: skip
    first = select_calibration(phos, 32, seed=5)
    assert first == select_calibration(phos, 32, seed=5)
    assert len(first) == 32 and len(set(first)) == 32
    q = pd.qcut(phos["vbur_min"], 4, labels=False)
    assert set(q.loc[first]) == {0, 1, 2, 3}


def test_family_names() -> None:
    assert family("mace-polar-1-l") == "mace"
    assert family("uma-s-1p2p1") == "uma"
    with pytest.raises(ValueError):
        family("xtb")


def _mace_cached() -> bool:
    return (Path.home() / ".cache" / "mace" / "MACEPOLAR1Lmodel").is_file()


@pytest.mark.mlip
@pytest.mark.skipif(not _mace_cached(), reason="MACE-POLAR-1-L weights not cached")
def test_mace_polar_pph3_matches_kraken(tmp_path: Path) -> None:
    from gymlab.descriptors.mlip_correction import mlip_descriptors

    d = mlip_descriptors(PPH3, ConformerGenerator(), cache=tmp_path)
    # kraken:17 (PPh3), DFT: vbur_min 28.16 %, Sterimol B1 4.29 / B5 6.32 Å, cone angle 159.0°
    assert abs(d["vbur_min"] - 28.16) < 1.5
    assert abs(d["sterimol_b1"] - 4.29) < 0.2 and abs(d["sterimol_b5"] - 6.32) < 0.3
    assert abs(d["cone_angle"] - 159.0) < 5


def test_weights_with_another_digest_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mace.calculators.foundations_models as fm

    from gymlab.descriptors import mlip

    fake = tmp_path / "MACE-POLAR-1-L.model"
    fake.write_bytes(b"not the release file")
    monkeypatch.setattr(fm, "download_mace_polar_checkpoint", lambda key: str(fake))
    with pytest.raises(mlip.UntrustedWeightsError):
        mlip.verified_checkpoint("polar-1-l")
    with pytest.raises(ValueError, match="no pinned digest"):
        mlip.verified_checkpoint("polar-9-x")
