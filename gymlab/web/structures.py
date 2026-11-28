"""2D chemical structure SVG rendering for the World Explorer (coastal dark theme).

- Substrates (122 molecules from ``configs/chemistry/substrates/``, GymLab's own enumeration):
  pre-rendered into ``gymlab/web/static/substrate_structures.json`` so Railway serves them
  statically without needing RDKit.
- In-domain phosphine ligands (12 original Shields + 80 D-086 two-gate safe kraken phosphines):
  kept out of Git (D-021); rendered locally via RDKit when installed, or served on Railway from
  ``$GYMLAB_DATA/reference/ligand_structures_v1.json`` after a one-time verified upload.
"""

from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
STATIC_SUBSTRATES = Path(__file__).resolve().parent / "static" / "substrate_structures.json"
STATIC_REAGENTS = Path(__file__).resolve().parent / "static" / "reagent_structures.json"
LIGAND_FILENAME = "ligand_structures_v1.json"
LIGAND_STRUCTURES_SHA256 = "7aeaf0385230dabf60fa77ee44806e50fa8127cdf87193c109647939c7755fa5"

# Textbook SMILES for the named bases and solvents in shields_direct_arylation.yaml
PLAY_REAGENT_SMILES: dict[str, dict[str, str]] = {
    "base": {
        "KOAc": "CC(=O)[O-].[K+]",
        "KOPiv": "CC(C)(C)C(=O)[O-].[K+]",
        "CsOAc": "CC(=O)[O-].[Cs+]",
        "CsOPiv": "CC(C)(C)C(=O)[O-].[Cs+]",
    },
    "solvent": {
        "BuOAc": "CCCCOC(C)=O",
        "p-Xylene": "Cc1ccc(C)cc1",
        "BuCN": "CCCC#N",
        "DMAc": "CC(=O)N(C)C",
    },
}

# Coastal dark atom palette (RGB 0..1) matching style.css
_PALETTE: dict[int, tuple[float, float, float]] = {
    0: (0.91, 0.93, 0.94),   # default / C: #e8eef0
    6: (0.91, 0.93, 0.94),   # C: soft sea-foam white
    7: (0.49, 0.74, 0.78),   # N: sea-glass teal #7cbcc6
    8: (0.83, 0.51, 0.48),   # O: muted coral #d4827a
    9: (0.49, 0.65, 0.77),   # F: cove sky #7ca5c4
    15: (0.52, 0.74, 0.64),  # P: coastal sage #84bda4
    16: (0.83, 0.69, 0.51),  # S: warm sand
    17: (0.49, 0.65, 0.77),  # Cl: cove sky
    19: (0.72, 0.64, 0.83),  # K: soft lavender
    35: (0.83, 0.64, 0.45),  # Br: warm sand #d4a373
    53: (0.72, 0.64, 0.83),  # I: soft slate-lavender
    55: (0.83, 0.64, 0.45),  # Cs: warm sand
}


def payload_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ligand_structures_path(data_dir: Path) -> Path:
    return data_dir / "reference" / LIGAND_FILENAME


def render_svg(smiles: str, width: int = 240, height: int = 148) -> str:
    """Render one SMILES into a compact, transparent coastal-dark 2D SVG using RDKit."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"invalid SMILES: {smiles!r}")
    rdDepictor.SetPreferCoordGen(False)
    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = 1.7
    opts.padding = 0.08
    opts.setAtomPalette(_PALETTE)
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    svg = str(drawer.GetDrawingText())
    svg = re.sub(r"^<\?xml[^>]*\?>\s*", "", svg)
    svg = re.sub(r"<!--.*?-->", "", svg, flags=re.S)
    svg = re.sub(r"<rect[^>]*style='[^']*fill:#FFFFFF[^']*'[^>]*/?>", "", svg)
    svg = re.sub(r"\s+", " ", svg).strip()
    # Make responsive via viewBox only
    svg = re.sub(r"width='[^']*' height='[^']*'", "", svg, count=1)
    return svg


def build_substrate_structures_file(chemistry: str = "shields_direct_arylation") -> Path:
    """Generate the committed static substrate SVG bundle from GymLab's own analogue CSV."""
    from gymlab.worlds import substrates

    lib = substrates.library(chemistry)
    roles: dict[str, list[dict[str, Any]]] = {}
    svgs: dict[str, str] = {}
    for role, group in lib.groupby("role", sort=True):
        rows = []
        for _, r in group.sort_values("similarity", ascending=False).iterrows():
            smi = str(r["smiles"])
            if smi not in svgs:
                svgs[smi] = render_svg(smi, width=210, height=130)
            rows.append({
                "smiles": smi,
                "similarity": round(float(r["similarity"]), 4),
                "electronic": round(float(r["electronic"]), 3),
                "steric": round(float(r["steric"]), 2),
            })
        roles[str(role)] = rows
    payload = {"chemistry": chemistry, "roles": roles, "svgs": svgs}
    STATIC_SUBSTRATES.write_text(
        json.dumps(payload, separators=(",", ":"), sort_keys=True), encoding="utf-8"
    )
    return STATIC_SUBSTRATES


def build_reagent_structures_file() -> Path:
    """Generate static coastal 2D SVGs for the 20 named reagents in shields_direct_arylation."""
    from gymlab.episode import runner
    from gymlab.worlds.ligands import catalogue

    cfg, _ = runner.config_and_pool("shields_direct_arylation")
    cat = catalogue(cfg)
    reagents: dict[str, dict[str, dict[str, str]]] = {"ligand": {}, "base": {}, "solvent": {}}
    for name, entry in cat.original.items():
        smi = str(cat.smiles[entry])
        reagents["ligand"][name] = {"smiles": smi, "svg": render_svg(smi, width=180, height=112)}
    for role in ("base", "solvent"):
        for name, smi in PLAY_REAGENT_SMILES[role].items():
            reagents[role][name] = {"smiles": smi, "svg": render_svg(smi, width=160, height=96)}
    payload = {
        "chemistry": cfg.chemistry,
        "substrates": {
            "1-bromo-2-fluorobenzene": "Fc1ccccc1Br",
            "1-methyl-1H-imidazole-4-carbonitrile": "Cn1cnc(C#N)c1",
        },
        "reagents": reagents,
    }
    STATIC_REAGENTS.write_text(
        json.dumps(payload, separators=(",", ":"), sort_keys=True), encoding="utf-8"
    )
    return STATIC_REAGENTS


@lru_cache(maxsize=1)
def build_ligand_structures_bytes() -> bytes:
    """Render 2D SVGs for the 92 in-domain phosphines (12 Shields + 80 two-gate safe, D-086)."""
    from gymlab.episode import runner
    from gymlab.worlds.ligands import catalogue

    cfg, _ = runner.config_and_pool("shields_direct_arylation")
    cat = catalogue(cfg)
    svgs: dict[str, str] = {}
    for entry, inside in cat.inside.items():
        if inside:
            key = str(entry)
            svgs[key] = render_svg(str(cat.smiles[key]), width=250, height=156)
    payload = {"catalogue": cfg.catalogue, "n_ligands": len(svgs), "svgs": svgs}
    return json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")


def load_ligand_structures_bytes(data_dir: Path) -> bytes | None:
    """Load the 92 in-domain ligand SVGs from the data volume, or render locally if RDKit works."""
    installed = ligand_structures_path(data_dir)
    if installed.exists():
        return installed.read_bytes()
    try:
        import rdkit  # noqa: F401
    except ImportError:
        return None
    try:
        return build_ligand_structures_bytes()
    except (FileNotFoundError, ValueError):
        return None
