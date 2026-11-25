"""MLIP descriptors for phosphines and their correction to kraken (plan, Section 3.5; D-028).

    uv run python -m gymlab.descriptors.mlip_correction --n 32

The plan's xTB route is replaced by the MLIP route (D-028). For each descriptor:

1. compute it from an MLIP conformer ensemble (gymlab.descriptors.conformer, .sterics) for
   kraken ligands chosen by seeded stratified sampling over the vbur_min × vmin quartiles;
2. fit a linear map from the MLIP value to kraken's value (DFT level; the cone angle is
   xTB level in kraken) on those ligands;
3. report R² and RMSE; a descriptor with R² < 0.8 is unreliable for mixing.

Vmin and HOMO have no MLIP counterpart, so a world with ligands outside kraken cannot use
them (PI decision, 25 Nov 2026). MACE-POLAR-1's charge on P is tested against kraken's NBO
charge on P.

Outputs: ``data/processed/descriptors/mlip_calibration_v0.csv`` (git-ignored, kraken-derived),
``gymlab/descriptors/tables/mlip_correction_v0.json`` (coefficients and fit statistics), and
``docs/mlip_correction_v0.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from gymlab.descriptors.catalogue import TABLES
from gymlab.descriptors.conformer import ConformerEnsemble, ConformerGenerator
from gymlab.descriptors.identity import Identity
from gymlab.descriptors.sterics import ensemble_descriptors

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "processed" / "conformers"
PHOSPHINES = ROOT / "data" / "processed" / "descriptors" / "phosphines_v0.csv"
SEED = 20261125
R2_MIN = 0.8  # plan, Section 3.5

# MLIP descriptor -> kraken column of the catalogue phosphine table
TARGETS = {
    "vbur_min": "vbur_min",
    "vbur_boltz": "vbur_boltz",
    "sterimol_b1": "sterimol_b1",
    "sterimol_b5": "sterimol_b5",
    "sterimol_l": "sterimol_l",
    "cone_angle": "cone_angle",
    "mlip_charge_p": "nbo_p",
}

logger = logging.getLogger(__name__)


def cache_path(smiles: str, cache: Path = CACHE) -> Path:
    key = hashlib.sha256(smiles.encode("utf-8")).hexdigest()[:20]
    return cache / f"{key}.npz"


def mlip_descriptors(
    smiles: str, generator: ConformerGenerator, cache: Path = CACHE
) -> dict[str, float]:
    """Descriptors of one phosphine; the conformer search runs once per molecule and model."""
    path = cache_path(smiles, cache)
    ensemble = ConformerEnsemble.load(path, smiles, generator.model_name)
    if ensemble is None:
        ensemble = generator(smiles)
        ensemble.save(path, smiles)
    return ensemble_descriptors(ensemble, smiles)


def select_calibration(phos: pd.DataFrame, n: int, seed: int = SEED) -> list[str]:
    """kraken IDs stratified over the vbur_min × vmin quartiles (16 strata), seeded.

    Only ligands RDKit parses, with one trivalent P and at most 80 heavy atoms, are eligible
    (the size cap bounds the cost of the search).
    """
    from rdkit import Chem

    eligible = []
    for key, smi in phos["smiles"].items():
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None or mol.GetNumHeavyAtoms() > 80:
            continue
        n_p = sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "P" and a.GetTotalDegree() <= 3)
        if n_p == 1:
            eligible.append(key)
    table = phos.loc[eligible]
    strata = pd.qcut(table["vbur_min"], 4, labels=False).astype(int) * 4 + pd.qcut(
        table["vmin"], 4, labels=False
    ).astype(int)
    rng = np.random.default_rng(seed)
    per = int(np.ceil(n / 16))
    chosen: list[str] = []
    for s in range(16):
        members = sorted(table.index[strata == s])
        k = min(per, len(members))
        chosen += [str(m) for m in rng.choice(members, size=k, replace=False)]
    if len(chosen) > n:  # drop the surplus at random, so no stratum is favoured
        chosen = [str(c) for c in rng.choice(chosen, size=n, replace=False)]
    return sorted(chosen, key=lambda k: int(k.split(":")[1]))


@dataclass(frozen=True)
class Correction:
    descriptor: str
    target: str
    intercept: float
    slope: float
    r2: float
    rmse: float
    n: int
    reliable: bool


def fit_correction(x: np.ndarray, y: np.ndarray, descriptor: str, target: str) -> Correction:
    """Ordinary least squares y ≈ a + b·x, with R² and RMSE on the fitted ligands."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    b, a = np.polyfit(x, y, 1)
    pred = a + b * x
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(ss_res / len(x)))
    return Correction(descriptor, target, float(a), float(b), float(r2), rmse, len(x),
                      bool(r2 >= R2_MIN))  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.descriptors.mlip_correction")
    parser.add_argument("--n", type=int, default=32, help="number of kraken ligands")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    phos = pd.read_csv(PHOSPHINES, index_col=0)
    ids = select_calibration(phos, args.n, args.seed)
    generator = ConformerGenerator()
    rows = []
    for i, kid in enumerate(ids, 1):
        smiles = canonical_smiles(str(phos.loc[kid, "smiles"]))
        start = time.perf_counter()
        try:
            values = mlip_descriptors(smiles, generator)
            status = "ok"
        except Exception as exc:  # report every failure, keep going
            logger.warning("%s failed: %s", kid, exc)
            values, status = {}, f"failed: {type(exc).__name__}: {exc}"
        seconds = time.perf_counter() - start
        kraken = {f"kraken_{t}": phos.loc[kid, t] for t in set(TARGETS.values())}
        mlip_values = {f"mlip_{k}": v for k, v in values.items()}
        rows.append({"kraken_id": kid, "smiles": smiles, "status": status,
                     "seconds": seconds, **mlip_values, **kraken})  # fmt: skip
        logger.info("[%d/%d] %s %s in %.0f s", i, len(ids), kid, status, seconds)
    calib = pd.DataFrame(rows)
    out = ROOT / "data" / "processed" / "descriptors" / "mlip_calibration_v0.csv"
    calib.to_csv(out, index=False, lineterminator="\n")

    good = calib[calib["status"] == "ok"]
    fits = [
        fit_correction(good[f"mlip_{d}"].to_numpy(float), good[f"kraken_{t}"].to_numpy(float), d, t)
        for d, t in TARGETS.items()
        if f"mlip_{d}" in good
    ]
    payload = {
        "catalogue_version": "v0",
        "model": generator.model_name,
        "seed": args.seed,
        "ligands": ids,
        "n_ok": len(good),
        "r2_min": R2_MIN,
        "corrections": [asdict(f) for f in fits],
    }
    (TABLES / "mlip_correction_v0.json").write_text(json.dumps(payload, indent=1) + "\n",
                                                    encoding="utf-8")  # fmt: skip
    write_report(calib, fits, generator.model_name, args.seed)
    for f in fits:
        print(f"{f.descriptor:14s} -> {f.target:12s} R2={f.r2:.3f} RMSE={f.rmse:.4g} n={f.n} "
              f"{'reliable' if f.reliable else 'UNRELIABLE'}")  # fmt: skip
    return 0


def canonical_smiles(smiles: str) -> str:
    """Canonical isomeric SMILES, so a cache key does not depend on the spelling."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"unparsable SMILES {smiles!r}")
    Identity.from_smiles(smiles)
    return str(Chem.MolToSmiles(mol))


def write_report(calib: pd.DataFrame, fits: list[Correction], model: str, seed: int) -> None:
    ok = calib[calib["status"] == "ok"]
    lines = [
        "# MLIP descriptors corrected to kraken, v0",
        "",
        "Generated by `uv run python -m gymlab.descriptors.mlip_correction`; do not edit by hand. "
        "Plan, Section 3.5, with the MLIP in place of xTB (D-028).",
        "",
        f"- Model: `{model}` (configs/descriptors/conformer_search.yaml). Seed {seed}.",
        f"- Ligands: {len(calib)} kraken DFT ligands, stratified over the vbur_min × vmin "
        f"quartiles; {len(ok)} completed. Median time per ligand "
        f"{ok['seconds'].median():.0f} s."
        if len(ok)
        else "- No ligand completed.",
        "",
        "| MLIP descriptor | kraken target | n | R² | RMSE | slope | intercept "
        "| Usable for mixing |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        *[
            f"| {f.descriptor} | {f.target} | {f.n} | {f.r2:.3f} | {f.rmse:.4g} | {f.slope:.4g} "
            f"| {f.intercept:.4g} | {'yes' if f.reliable else '**no** (R² < 0.8)'} |"
            for f in fits
        ],
        "",
        "Vmin and HOMO have no MLIP counterpart. A world whose ligands include any outside "
        "kraken must choose its ligand descriptors from the rows marked usable.",
        "",
    ]
    failed = calib[calib["status"] != "ok"]
    if len(failed):
        lines += [
            "Failures:",
            "",
            *[f"- {r.kraken_id}: {r.status}" for r in failed.itertuples()],
            "",
        ]
    (ROOT / "docs" / "mlip_correction_v0.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
