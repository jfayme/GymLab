"""Conformer ensembles from RDKit embedding and MLIP relaxation (D-028).

Ported from J. Ayme's bo_attention_smc (``core/conformer.py``) and its cage_prediction
variant (``conformer.py``), which run the same pipeline with a swappable MLIP. The four
stages are kept as written there; each cuts down the structures passed to the next:

1. embedding with RDKit ETKDGv3, scaled to the rotatable-bond count;
2. optimisation with a classical force field (MMFF94, or UFF for elements MMFF lacks);
3. clustering of the low-energy survivors on heavy-atom RMSD, one representative each;
4. relaxation of those representatives with the MLIP (``gymlab.descriptors.mlip``),
   then removal of duplicate minima.

GymLab changes:
- settings come from ``configs/descriptors/conformer_search.yaml`` (validated);
- the calculator can be injected (tests use a cheap stand-in);
- the MLIP's atomic charges are kept per conformer, when the model gives them;
- the model name is stored with a saved ensemble, as in cage_prediction, so an ensemble
  computed with another MLIP is searched again rather than mixed in.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolAlign, rdMolDescriptors
from rdkit.ML.Cluster import Butina

from gymlab.config.loader import read_yaml
from gymlab.descriptors import mlip

logger = logging.getLogger(__name__)

EV_TO_KCAL = 23.060547830619  # kcal/mol per eV (ase.units.mol / ase.units.kcal)
KB_EV = 8.617333262e-5  # Boltzmann constant, eV/K


class ConformerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    confs_per_rot_bond: int
    max_conformers: int
    seed: int
    small_ring_torsions: bool
    prune_rms_thresh: float
    n_threads: int
    max_iters: int
    mmff_window_kcal: float
    rmsd_cluster_thresh: float
    max_automorphisms: int
    pre_filter_conf_max: int
    fmax: float
    opt_steps: int
    log_every: int
    dedup_energy_kcal: float
    dedup_rmsd: float
    max_final: int


def load_conformer_settings(path: Path = mlip.SETTINGS_FILE) -> ConformerSettings:
    return ConformerSettings.model_validate(read_yaml(path)["conformer"])


@dataclass(frozen=True)
class ConformerEnsemble:
    """Relaxed conformers of one molecule, lowest MLIP energy first.

    Attributes
    ----------
    numbers
        Atomic numbers, shape (N,), int64; atom order is that of the RDKit molecule with
        explicit hydrogens.
    coords
        Cartesian coordinates in Angstrom, shape (K, N, 3), float32.
    energies
        MLIP energy of each conformer in eV, shape (K,), float64.
    charge, multiplicity
        Total charge and spin multiplicity.
    model
        The MLIP the energies come from.
    charges
        MLIP atomic charges per conformer, shape (K, N), when the model gives them.
    """

    numbers: np.ndarray
    coords: np.ndarray
    energies: np.ndarray
    charge: int
    multiplicity: int
    model: str
    charges: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.energies)

    @property
    def relative_energies_kcal(self) -> np.ndarray:
        return np.asarray((self.energies - self.energies.min()) * EV_TO_KCAL)

    def boltzmann_weights(self, temperature: float = 298.15) -> np.ndarray:
        """Populations from the MLIP energies over the minima found (not an exhaustive
        sample, so a smooth weighting rather than a thermodynamic quantity)."""
        weights = np.exp(-(self.energies - self.energies.min()) / (KB_EV * temperature))
        return np.asarray(weights / weights.sum())

    def save(self, path: Path, smiles: str) -> None:
        """Write to .npz under a temporary name, then move into place (no pickles)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        arrays: dict[str, Any] = {
            "smiles": np.array(smiles),
            "numbers": self.numbers,
            "coords": self.coords,
            "energies": self.energies,
            "charge": np.int64(self.charge),
            "multiplicity": np.int64(self.multiplicity),
            "model": np.array(self.model),
        }
        if self.charges is not None:
            arrays["charges"] = self.charges
        with temporary.open("wb") as handle:
            np.savez(handle, **arrays)
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path, smiles: str, model: str) -> ConformerEnsemble | None:
        """Read an ensemble, or None if missing, for another molecule or another MLIP."""
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["smiles"]) != smiles:
                logger.warning("%s holds another molecule than %r", path, smiles)
                return None
            if str(saved["model"]) != model:
                logger.info("%s holds %s energies, not %s", path, saved["model"], model)
                return None
            return cls(
                numbers=saved["numbers"],
                coords=saved["coords"],
                energies=saved["energies"],
                charge=int(saved["charge"]),
                multiplicity=int(saved["multiplicity"]),
                model=str(saved["model"]),
                charges=saved["charges"] if "charges" in saved.files else None,
            )


CalculatorFactory = Callable[[int, int], Any]


class ConformerGenerator:
    """RDKit embedding plus MLIP relaxation; call an instance on a SMILES string."""

    def __init__(
        self,
        settings: ConformerSettings | None = None,
        mlip_settings: mlip.MLIPSettings | None = None,
        calculator_factory: CalculatorFactory | None = None,
        model_name: str | None = None,
    ) -> None:
        self.s = settings or load_conformer_settings()
        self.mlip_settings = mlip_settings or mlip.load_mlip_settings()
        ms = self.mlip_settings
        self.calculator_factory = calculator_factory or (
            lambda charge, spin: mlip.calculator(ms, charge=charge, spin=spin)
        )
        self.model_name = model_name or ms.model

    def __call__(self, smiles: str) -> ConformerEnsemble:
        mol, conf_ids, results = self.generate_rdkit_conformers(smiles)
        return self.conformer_search(mol, conf_ids, results)

    def generate_rdkit_conformers(self, smiles: str) -> tuple[Any, list[int], list[Any]]:
        """Embed and force-field optimise a pool scaled to the rotatable-bond count."""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
        mol = Chem.AddHs(mol)
        n_rot = rdMolDescriptors.CalcNumRotatableBonds(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = self.s.seed
        params.useSmallRingTorsions = self.s.small_ring_torsions
        params.numThreads = self.s.n_threads
        params.pruneRmsThresh = self.s.prune_rms_thresh
        n_confs = min(self.s.confs_per_rot_bond * (n_rot + 1), self.s.max_conformers)
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_confs, params=params))
        if not conf_ids:
            raise RuntimeError(f"ETKDG failed to embed a conformer for {smiles!r}")
        # MMFF94 has no parameters for some elements (B, As, Se, K, Cs, ...); UFF covers them
        if AllChem.MMFFHasAllMoleculeParams(mol):
            results = AllChem.MMFFOptimizeMoleculeConfs(
                mol, maxIters=self.s.max_iters, numThreads=self.s.n_threads
            )
        else:
            results = AllChem.UFFOptimizeMoleculeConfs(
                mol, maxIters=self.s.max_iters, numThreads=self.s.n_threads
            )
        logger.info("%r: %d rotatable bonds, %d conformers embedded", smiles, n_rot, len(conf_ids))
        return mol, conf_ids, list(results)

    def conformer_search(
        self, mol: Any, conf_ids: list[int], results: list[Any]
    ) -> ConformerEnsemble:
        """Relax the cluster representatives with the MLIP; sort, deduplicate, keep the lowest."""
        from ase import Atoms
        from ase.optimize import BFGS

        smiles = Chem.MolToSmiles(mol)
        charge = Chem.GetFormalCharge(mol)
        multiplicity = Descriptors.NumRadicalElectrons(mol) + 1
        numbers = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
        selected, _ = self._cluster_conf_select(mol, conf_ids, results)
        calc = self.calculator_factory(charge, multiplicity)

        relaxed = []
        for i, conf_id in enumerate(selected, 1):
            atoms = Atoms(numbers=numbers, positions=mol.GetConformer(conf_id).GetPositions())
            atoms.calc = calc
            converged = BFGS(atoms, logfile=None).run(fmax=self.s.fmax, steps=self.s.opt_steps)
            energy = float(atoms.get_potential_energy())
            charges = calc.results.get("charges")
            relaxed.append({
                "conf_id": conf_id,
                "positions": atoms.get_positions().copy(),
                "energy_eV": energy,
                "charges": None if charges is None else np.asarray(charges, float).copy(),
                "converged": bool(converged),
            })  # fmt: skip
            if i % self.s.log_every == 0:
                logger.info("relaxed %d/%d conformers for %r", i, len(selected), smiles)

        optimised = sorted((c for c in relaxed if c["converged"]), key=lambda c: c["energy_eV"])
        if not optimised:
            raise RuntimeError(f"every conformer failed MLIP relaxation for {smiles!r}")
        e_min = optimised[0]["energy_eV"]
        for c in optimised:
            c["rel_energy_kcal"] = (c["energy_eV"] - e_min) * EV_TO_KCAL
        unique = self._remove_duplicates(mol, optimised)[: self.s.max_final]
        logger.info("%s: %d relaxed -> %d unique minima kept", smiles, len(optimised), len(unique))
        have_charges = all(c["charges"] is not None for c in unique)
        return ConformerEnsemble(
            numbers=np.asarray(numbers, dtype=np.int64),
            coords=np.stack([c["positions"] for c in unique]).astype(np.float32),
            energies=np.asarray([c["energy_eV"] for c in unique], dtype=np.float64),
            charge=int(charge),
            multiplicity=int(multiplicity),
            model=self.model_name,
            charges=np.stack([c["charges"] for c in unique]) if have_charges else None,
        )

    @staticmethod
    def _strip_terminal_atoms(mol_no_h: Any) -> Any:
        """Drop heavy atoms bonded to one other heavy atom (CF3 fluorines, isopropyl methyls):
        interchangeable atoms that make the symmetry-aware RMSD expensive."""
        core = Chem.RWMol(mol_no_h)
        for idx in sorted((a.GetIdx() for a in mol_no_h.GetAtoms() if a.GetDegree() == 1),
                          reverse=True):  # fmt: skip
            core.RemoveAtom(idx)
        return core.GetMol()

    def _rmsd_reference(self, mol_no_h: Any, smiles: str) -> Any:
        n_automorphisms = len(
            mol_no_h.GetSubstructMatches(
                mol_no_h, uniquify=False, useChirality=False, maxMatches=self.s.max_automorphisms
            )
        )
        if n_automorphisms < self.s.max_automorphisms:
            return mol_no_h
        core = self._strip_terminal_atoms(mol_no_h)
        logger.warning(
            "%s: at least %d symmetry mappings; clustering on the %d-atom core",
            smiles, self.s.max_automorphisms, core.GetNumAtoms(),
        )  # fmt: skip
        return core

    def _cluster_conf_select(
        self, mol: Any, conf_ids: list[int], results: list[Any]
    ) -> tuple[list[int], dict[int, float]]:
        """Drop non-converged and out-of-window force-field conformers, cluster the rest on
        heavy-atom RMSD, keep the lowest of each cluster, and cap the count."""
        smiles = Chem.MolToSmiles(mol)
        energy_by_id = {
            conf_id: float(energy)
            for conf_id, (status, energy) in zip(conf_ids, results, strict=True)
            if status == 0
        }
        if not energy_by_id:
            raise RuntimeError(f"no conformer survived force-field optimisation for {smiles!r}")
        ranked = sorted(energy_by_id, key=energy_by_id.__getitem__)
        cutoff = energy_by_id[ranked[0]] + self.s.mmff_window_kcal
        in_window = [cid for cid in ranked if energy_by_id[cid] <= cutoff]
        rmsd_mol = self._rmsd_reference(Chem.RemoveHs(mol), smiles)
        cluster_mol = Chem.Mol(rmsd_mol)
        cluster_mol.RemoveAllConformers()
        for conf_id in in_window:
            cluster_mol.AddConformer(Chem.Conformer(rmsd_mol.GetConformer(conf_id)), assignId=True)
        if len(in_window) == 1:
            representatives = list(in_window)
        else:
            rmsd_matrix = rdMolAlign.GetAllConformerBestRMS(
                cluster_mol, numThreads=self.s.n_threads
            )
            clusters = Butina.ClusterData(
                data=rmsd_matrix, nPts=len(in_window), distThresh=self.s.rmsd_cluster_thresh,
                isDistData=True, reordering=True,
            )  # fmt: skip
            representatives = [
                in_window[min(cluster, key=lambda pos: energy_by_id[in_window[pos]])]
                for cluster in clusters
            ]
        representatives.sort(key=energy_by_id.__getitem__)
        selected = representatives[: self.s.pre_filter_conf_max]
        logger.info(
            "%s: %d embedded -> %d in window -> %d clusters -> %d to the MLIP",
            smiles, len(conf_ids), len(in_window), len(representatives), len(selected),
        )  # fmt: skip
        return selected, energy_by_id

    def _remove_duplicates(self, mol: Any, optimised: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Two minima are the same only if both their energies (dedup_energy_kcal) and their
        heavy-atom RMSD (dedup_rmsd) agree."""
        relaxed_mol = Chem.Mol(mol)
        relaxed_mol.RemoveAllConformers()
        for entry in optimised:
            conformer = Chem.Conformer(relaxed_mol.GetNumAtoms())
            conformer.SetPositions(np.asarray(entry["positions"], dtype=float))
            entry["rms_id"] = relaxed_mol.AddConformer(conformer, assignId=True)
        rms_mol = Chem.RemoveHs(relaxed_mol)
        uniques: list[dict[str, Any]] = []
        for entry in optimised:
            duplicate = False
            for kept in uniques:
                if (
                    abs(entry["rel_energy_kcal"] - kept["rel_energy_kcal"])
                    >= self.s.dedup_energy_kcal
                ):
                    continue
                rmsd = rdMolAlign.GetBestRMS(
                    Chem.Mol(rms_mol), rms_mol, entry["rms_id"], kept["rms_id"],
                    numThreads=self.s.n_threads,
                )  # fmt: skip
                if rmsd < self.s.dedup_rmsd:
                    duplicate = True
                    break
            if not duplicate:
                uniques.append(entry)
        return uniques
