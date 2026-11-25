"""The machine-learned interatomic potential (MLIP) for computed descriptors (D-028).

It replaces xTB for geometry work: conformer relaxation, and so every steric descriptor.
It gives no Vmin or HOMO. MACE-POLAR-1 returns atomic charges, so a charge on P is
available as a stand-in for kraken's NBO charge.

Ported, with simplifications, from J. Ayme's cage_prediction (mlip.py): the same model
dispatch and the same charge-and-spin calculator wrapper, without the AIMNet2 ensemble and
the AnySolv solvation, which ligand descriptors (gas phase, as kraken's DFT) do not need.

- ``mace-polar-1-{s,m,l}``: MACE-POLAR-1 (Batatia et al., arXiv:2602.19411), OMol25
  (wB97M-V/def2-TZVPD); weights under the ASL licence, cached by mace-torch.
- ``uma-*``: not available in GymLab's environment (fairchem-core needs torch 2.13 and an
  e3nn version that conflicts with MACE). Run it through a separate environment.

On Windows, torch.compile needs Triton, which is unavailable, so dynamo is switched off
before the first model is built (as in cage_prediction).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from gymlab.config.loader import read_yaml

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

ROOT = Path(__file__).resolve().parents[2]
SETTINGS_FILE = ROOT / "configs" / "descriptors" / "conformer_search.yaml"


class MLIPSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    device: str = "cuda"
    default_dtype: Literal["float32", "float64"] = "float64"


def load_mlip_settings(path: Path = SETTINGS_FILE) -> MLIPSettings:
    return MLIPSettings.model_validate(read_yaml(path)["mlip"])


def family(model: str) -> str:
    """The model family a name belongs to: "mace" or "uma"."""
    if model.startswith("mace-polar-1-"):
        return "mace"
    if model.startswith("uma"):
        return "uma"
    raise ValueError(f"unknown MLIP {model!r}; expected mace-polar-1-s|m|l")


def resolved_device(device: str) -> str:
    import torch

    if device.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return device


# SHA-256 of the official release assets (github.com/ACEsuit/mace-foundations, release
# "mace_polar_1", digests from the GitHub API, 25 Nov 2026). MACE model files are torch
# pickles, loaded with weights_only=False, so only these exact files may be loaded
# (docs/decisions.md, D-030).
WEIGHTS_SHA256 = {
    "polar-1-s": "e4495612037b3b3312633182882a38a694ecac9ea0be2b9889ac0b2a84a99510",
    "polar-1-m": "fab8b8713c832f31a2a853aaa22fd638be8a369cbf5095e6b3e982a18d10e93a",
    "polar-1-l": "9f65f8dc6ddaff1d631e299cb531376a7da5e68d1bef04f34a2d5073d5ef114b",
}


class UntrustedWeightsError(RuntimeError):
    """A model file whose SHA-256 differs from the pinned release digest."""


def verified_checkpoint(key: str) -> Path:
    """Download (if needed) and return a MACE-POLAR-1 checkpoint after checking its SHA-256."""
    import hashlib

    from mace.calculators.foundations_models import download_mace_polar_checkpoint

    if key not in WEIGHTS_SHA256:
        raise ValueError(f"no pinned digest for {key!r}; known: {sorted(WEIGHTS_SHA256)}")
    path = Path(download_mace_polar_checkpoint(key))
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    if digest.hexdigest() != WEIGHTS_SHA256[key]:
        raise UntrustedWeightsError(f"{path}: SHA-256 {digest.hexdigest()} is not the release's")
    return path


@lru_cache(maxsize=4)
def _gas_model(settings: MLIPSettings) -> Any:
    """The gas-phase ASE calculator of the model, built once per settings."""
    if family(settings.model) == "uma":
        raise NotImplementedError(
            "UMA is not installed in GymLab's environment (fairchem-core needs torch 2.13 and "
            "e3nn 0.6, which conflict with MACE); run it through a separate environment"
        )
    from mace.calculators import mace_polar

    key = settings.model.removeprefix("mace-")  # "mace-polar-1-l" -> "polar-1-l"
    return mace_polar(
        model=str(verified_checkpoint(key)),  # checked before it is unpickled
        device=resolved_device(settings.device),
        default_dtype=settings.default_dtype,
    )


def calculator(settings: MLIPSettings, charge: int = 0, spin: int = 1) -> Any:
    """An ASE calculator for a molecule of the given total charge and spin multiplicity.

    The model reads ``charge`` and ``spin`` from ``atoms.info``. The wrapper sets them on a
    copy, so the caller's Atoms objects need no preparation (as in cage_prediction).
    """
    from ase.calculators.calculator import Calculator, all_changes

    gas = _gas_model(settings)

    class Molecular(Calculator):
        # ASE declares this an instance attribute, so it stays a plain list
        implemented_properties: list[str] = ["energy", "free_energy", "forces", "charges"]  # noqa: RUF012

        def calculate(
            self,
            atoms: Any = None,
            properties: Any = ("energy",),
            system_changes: Any = all_changes,
        ) -> None:
            super().calculate(atoms, properties, system_changes)
            assert self.atoms is not None
            probe = self.atoms.copy()
            probe.info.update({"charge": int(charge), "spin": int(spin)})
            probe.calc = gas
            energy = float(probe.get_potential_energy())
            self.results = {
                "energy": energy,
                "free_energy": energy,
                "forces": np.asarray(probe.get_forces(), dtype=float),
            }
            charges = gas.results.get("charges")
            if charges is not None:
                self.results["charges"] = np.asarray(charges, dtype=float).ravel()

    return Molecular()
