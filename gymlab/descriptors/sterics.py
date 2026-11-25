"""Steric descriptors of a phosphine conformer ensemble, computed as kraken computes them (D-028).

Ported from kraken's DFT workflow (Gensch et al., J. Am. Chem. Soc. 2022, 144, 1205; code at
github.com/the-matter-lab/kraken, MIT licence: ``conf_selection_and_DFT/PL_dft_library_201027.py``,
``add_valence`` and ``morfeus_properties``):

- a dummy Pd is placed 2.28 Å from P, opposite the normalised sum of the (P − neighbour)
  vectors (kraken SI p. 8, Fig. S2);
- buried volume: morfeus ``BuriedVolume`` with the dummy as metal, the dummy excluded and
  the z axis on P; morfeus defaults (Bondi radii × 1.17, 3.5 Å sphere, H excluded, mesh
  0.001), as kraken SI p. 12 states. Reported as %Vbur = Å³ / 1.8;
- Sterimol from the dummy to P with Paton's radii (Bondi, H 1.09 Å) and 3,600 rotation
  vectors.

Added here: the exact cone angle (morfeus ``ConeAngle``) about the dummy Pd. kraken gives it
only at xTB level for Ni(CO)₃ complexes, so this free-ligand value is corrected to kraken's
like every other descriptor. Also the MLIP charge on P (MACE-POLAR-1), the stand-in for
kraken's NBO charge.

Ensemble statistics follow kraken (SI Table S3): Boltzmann average at 298.15 K (from the
MLIP energies) and the minimum over conformers.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from rdkit import Chem

from gymlab.descriptors.conformer import ConformerEnsemble

PD_DISTANCE = 2.28  # Å, the representative P–Pd distance (kraken SI p. 8)
VBUR_TO_PERCENT = 1 / 1.8  # Å³ -> %Vbur for a 3.5 Å sphere (kraken SI p. 12)


def phosphorus_index(mol_h: Any) -> tuple[int, list[int]]:
    """The one trivalent P (at most three neighbours, H included) and its neighbours.

    kraken takes "P with at most three bonded atoms", which excludes phosphonium and
    phosphate P (PL_dft_library_201027.py).
    """
    candidates = [a for a in mol_h.GetAtoms() if a.GetSymbol() == "P" and a.GetDegree() <= 3]
    if len(candidates) != 1:
        raise ValueError(f"expected one trivalent P, found {len(candidates)}")
    p = candidates[0]
    return p.GetIdx(), [n.GetIdx() for n in p.GetNeighbors()]


def with_dummy(
    numbers: np.ndarray, coords: np.ndarray, p_idx: int, neighbours: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Add the dummy Pd and reorder as kraken does: P, Pd, P's neighbours, then the rest."""
    vec = np.sum(coords[p_idx] - coords[neighbours], axis=0)
    dummy = coords[p_idx] + PD_DISTANCE * vec / np.linalg.norm(vec)
    rest = [i for i in range(len(numbers)) if i != p_idx and i not in neighbours]
    order = [p_idx, *neighbours, *rest]
    new_numbers = np.concatenate([[numbers[p_idx], 46], numbers[order[1:]]])
    new_coords = np.vstack([coords[p_idx], dummy, coords[order[1:]]])
    return new_numbers.astype(int), new_coords


def conformer_sterics(
    numbers: np.ndarray, coords: np.ndarray, p_idx: int, neighbours: list[int]
) -> dict[str, float]:
    """Buried volume (Å³), Sterimol B1, B5, L (Å) and cone angle (degrees) of one conformer."""
    import morfeus
    from morfeus.utils import get_radii

    elements, xyz = with_dummy(numbers, np.asarray(coords, dtype=float), p_idx, neighbours)
    elements_list = [int(z) for z in elements]
    # morfeus indices are 1-based: P = 1, the dummy Pd = 2
    bv = morfeus.BuriedVolume(elements_list, xyz, 2, excluded_atoms=[2], z_axis_atoms=[1])
    radii = np.array(get_radii(elements_list, radii_type="bondi"), dtype=float)
    radii[radii == 1.2] = 1.09  # Paton's hydrogen radius, as kraken
    sterimol = morfeus.Sterimol(elements_list, xyz, 2, 1, radii=radii, n_rot_vectors=3600)
    # about the dummy Pd; "internal" avoids the optional compiled libconeangle
    cone = morfeus.ConeAngle(elements_list, xyz, 2, method="internal")
    return {
        "vbur": float(bv.buried_volume),
        "sterimol_b1": float(sterimol.B_1_value),
        "sterimol_b5": float(sterimol.B_5_value),
        "sterimol_l": float(sterimol.L_value),
        "cone_angle": float(cone.cone_angle),
    }


def ensemble_descriptors(
    ensemble: ConformerEnsemble, smiles: str, temperature: float = 298.15
) -> dict[str, float]:
    """Catalogue descriptors of a phosphine from its MLIP conformer ensemble.

    Names follow the catalogue (``vbur_min``, ``vbur_boltz``, ``sterimol_*``, ``cone_angle``)
    plus ``mlip_charge_p``; every value is uncorrected (the MLIP-to-kraken correction is
    applied separately, gymlab.descriptors.mlip_correction).
    """
    mol_h = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if [a.GetAtomicNum() for a in mol_h.GetAtoms()] != ensemble.numbers.tolist():
        raise ValueError("ensemble atoms do not match the SMILES (atom order differs)")
    p_idx, neighbours = phosphorus_index(mol_h)
    per_conf = [
        conformer_sterics(ensemble.numbers, xyz, p_idx, neighbours) for xyz in ensemble.coords
    ]
    w = ensemble.boltzmann_weights(temperature)

    def boltz(key: str) -> float:
        return float(np.sum(w * np.array([c[key] for c in per_conf])))

    out = {
        "vbur_min": min(c["vbur"] for c in per_conf) * VBUR_TO_PERCENT,
        "vbur_boltz": boltz("vbur") * VBUR_TO_PERCENT,
        "sterimol_b1": boltz("sterimol_b1"),
        "sterimol_b5": boltz("sterimol_b5"),
        "sterimol_l": boltz("sterimol_l"),
        "cone_angle": boltz("cone_angle"),
        "n_conformers": float(len(ensemble)),
    }
    if ensemble.charges is not None:
        out["mlip_charge_p"] = float(np.sum(w * ensemble.charges[:, p_idx]))
    return out
