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
STATIC_BASES = Path(__file__).resolve().parent / "static" / "base_structures.json"
LIGAND_FILENAME = "ligand_structures_v1.json"
LIGAND_STRUCTURES_SHA256 = "7aeaf0385230dabf60fa77ee44806e50fa8127cdf87193c109647939c7755fa5"
SOLVENT_FILENAME = "solvents_v1.json"
SOLVENT_BUNDLE_SHA256 = "2ae73e71cea3053eb245865310f8485516c3c9579fe6746cb72d19cd45128900"
_LAST_SOLVENT_BUNDLE: tuple[Any, bytes] | None = None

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

# Textbook SMILES for all 20 alkali-metal alkanoate bases (D-093)
_ANION_SMILES: dict[str, str] = {
    "OAc": "CC(=O)[O-]",
    "O2CEt": "CCC(=O)[O-]",
    "O2CiPr": "CC(C)C(=O)[O-]",
    "OPiv": "CC(C)(C)C(=O)[O-]",
}
BASE_CATALOGUE_SMILES: dict[str, str] = {
    f"{cat}{an}": f"{smi}.[{cat}+]"
    for an, smi in _ANION_SMILES.items()
    for cat in ("Li", "Na", "K", "Rb", "Cs")
}

# Coastal dark atom palette (RGB 0..1) matching style.css
_PALETTE: dict[int, tuple[float, float, float]] = {
    0: (0.91, 0.93, 0.94),  # default / C: #e8eef0
    3: (0.52, 0.74, 0.64),  # Li: coastal sage
    6: (0.91, 0.93, 0.94),  # C: soft sea-foam white
    7: (0.49, 0.74, 0.78),  # N: sea-glass teal #7cbcc6
    8: (0.83, 0.51, 0.48),  # O: muted coral #d4827a
    9: (0.49, 0.65, 0.77),  # F: cove sky #7ca5c4
    11: (0.49, 0.65, 0.77),  # Na: cove sky
    15: (0.52, 0.74, 0.64),  # P: coastal sage #84bda4
    16: (0.83, 0.69, 0.51),  # S: warm sand
    17: (0.49, 0.65, 0.77),  # Cl: cove sky
    19: (0.72, 0.64, 0.83),  # K: soft lavender
    35: (0.83, 0.64, 0.45),  # Br: warm sand #d4a373
    37: (0.78, 0.68, 0.85),  # Rb: pale lavender
    53: (0.72, 0.64, 0.83),  # I: soft slate-lavender
    55: (0.83, 0.64, 0.45),  # Cs: warm sand
}


def payload_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ligand_structures_path(data_dir: Path) -> Path:
    return data_dir / "reference" / LIGAND_FILENAME


def solvent_bundle_path(data_dir: Path) -> Path:
    return data_dir / "reference" / SOLVENT_FILENAME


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
            rows.append(
                {
                    "smiles": smi,
                    "similarity": round(float(r["similarity"]), 4),
                    "electronic": round(float(r["electronic"]), 3),
                    "steric": round(float(r["steric"]), 2),
                }
            )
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


def build_base_structures_file() -> Path:
    """Generate committed static coastal 2D SVGs for all 20 alkali-metal alkanoate bases (D-093)."""
    svgs = {
        name: {"smiles": smi, "svg": render_svg(smi, width=190, height=114)}
        for name, smi in sorted(BASE_CATALOGUE_SMILES.items())
    }
    payload = {"factor": "base", "n_bases": len(svgs), "items": svgs}
    STATIC_BASES.write_text(
        json.dumps(payload, separators=(",", ":"), sort_keys=True), encoding="utf-8"
    )
    return STATIC_BASES


@lru_cache(maxsize=1)
def _load_base_structures() -> dict[str, dict[str, str]]:
    if not STATIC_BASES.exists():
        return {}
    raw = json.loads(STATIC_BASES.read_text(encoding="utf-8"))
    items: dict[str, dict[str, str]] = raw.get("items", {})
    return items


def base_catalogue_payload(cfg: Any) -> dict[str, Any]:
    """API payload for the 20 alkali-metal alkanoate bases (4 Shields + D-094 pool + context)."""
    from gymlab.worlds.components import base_catalogue

    cat = base_catalogue(cfg)
    svgs = _load_base_structures()
    orig_set = set(cat.original.values())
    pool_list = list(cat.pool)  # the fixed pool only, never every level inside the hull (D-094)
    pool_set = set(pool_list)
    dist_s = getattr(cat, "distance", None)
    items = []
    for name in cat.z.index:
        row = cat.info.loc[name]
        zrow = cat.z.loc[name]
        struct = svgs.get(str(name), {})
        is_orig = str(name) in orig_set
        items.append(
            {
                "name": str(name),
                "entry": str(name),
                "anion": str(row["anion"]),
                "cation": str(row["cation"]),
                "is_original": is_orig,
                "inside": bool(cat.inside[name]),
                "in_pool": is_orig or str(name) in pool_set,
                "distance": round(float(dist_s[name]), 4) if dist_s is not None else 0.0,
                "z": [round(float(zrow[d]), 4) for d in cat.descriptors],
                "raw": {
                    "anion_volume": round(float(row["anion_volume"]), 2),
                    "cation_radius": round(float(row["cation_radius"]), 3),
                    "pka_water": round(float(row["pka_water"]), 2),
                },
                "smiles": struct.get("smiles", BASE_CATALOGUE_SMILES.get(str(name), "")),
                "svg": struct.get("svg", ""),
            }
        )
    return {
        "catalogue": cfg.catalogue,
        "factor": "base",
        "descriptors": list(cat.descriptors),
        "labels": ["Anion volume (z)", "Cation radius (z)"],
        "original": [{"name": k, "entry": v} for k, v in cat.original.items()],
        "pool": pool_list,
        "n_eligible": len(items),
        "n_inside": sum(1 for x in items if x["inside"]),
        "n_pool": sum(1 for x in items if x["in_pool"]),
        "n_new_pool": len(pool_list),
        "n_new_eligible": sum(1 for x in items if not x["is_original"]),
        "n_new_inside": sum(1 for x in items if x["inside"] and not x["is_original"]),
        "items": items,
    }


def solvents_available(data_dir: Path, cfg: Any) -> bool:
    """Whether the Lapkin solvent catalogue is available on this server."""
    if solvent_bundle_path(data_dir).exists():
        return True
    from gymlab.worlds import components as comp

    try:
        comp.solvent_catalogue(cfg)
    except (FileNotFoundError, OSError, ImportError, ValueError):
        return False
    return True


def build_solvent_bundle_bytes() -> bytes:
    """Build the 82 eligible Lapkin solvents bundle + coastal 2D SVGs (kept out of Git, D-093)."""
    global _LAST_SOLVENT_BUNDLE
    from gymlab.episode import runner
    from gymlab.worlds import components as comp

    cfg, _ = runner.config_and_pool("shields_direct_arylation")
    cat = comp.solvent_catalogue(cfg)
    if _LAST_SOLVENT_BUNDLE is not None and _LAST_SOLVENT_BUNDLE[0] is cat:
        return _LAST_SOLVENT_BUNDLE[1]
    try:
        import rdkit  # noqa: F401
    except ImportError:
        has_rdkit = False
    else:
        has_rdkit = True
    orig_entries = set(cat.original.values())
    pool_list = list(cat.pool)  # the fixed pool only, never every level inside the hull (D-094)
    pool_set = set(pool_list)
    dist_s = getattr(cat, "distance", None)
    items = []
    for entry in sorted(n for n in cat.z.index if bool(cat.eligible[n])):
        row = cat.info.loc[entry]
        zrow = cat.z.loc[entry]
        smi = str(row["smiles"])
        is_orig = str(entry) in orig_entries
        items.append(
            {
                "entry": str(entry),
                "name": cat.name_of(str(entry)),
                "is_original": is_orig,
                "inside": bool(cat.inside[entry]),
                "in_pool": is_orig or str(entry) in pool_set,
                "distance": round(float(dist_s[entry]), 4) if dist_s is not None else 0.0,
                "cas": str(row["cas"]),
                "formula": str(row["formula"]),
                "smiles": smi,
                "z": [round(float(zrow[d]), 6) for d in cat.descriptors],
                "raw": {
                    "dielectric": round(float(row["dielectric"]), 3),
                    "hba": round(float(row["hba"]), 4),
                    "hbd": round(float(row["hbd"]), 4),
                    "boiling_point": round(float(row["boiling_point"]), 1),
                    "melting_point": round(float(row["melting_point"]), 1),
                },
                "svg": render_svg(smi, width=210, height=130) if (smi and has_rdkit) else "",
            }
        )
    payload = {
        "catalogue": cfg.catalogue,
        "factor": "solvent",
        "descriptors": list(cat.descriptors),
        "labels": ["Dielectric constant (z)", "H-bond acceptor HBA (z)"],
        "original": [{"name": k, "entry": v} for k, v in cat.original.items()],
        "pool": pool_list,
        "n_eligible": len(items),
        "n_inside": sum(1 for x in items if x["inside"]),
        "n_pool": sum(1 for x in items if x["in_pool"]),
        "n_new_pool": len(pool_list),
        "n_new_eligible": sum(1 for x in items if not x["is_original"]),
        "n_new_inside": sum(1 for x in items if x["inside"] and not x["is_original"]),
        "items": items,
    }
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    _LAST_SOLVENT_BUNDLE = (cat, raw)
    return raw


def load_solvent_bundle_bytes(data_dir: Path) -> bytes | None:
    """Load the 82 eligible solvents bundle from the data volume, or build locally if possible."""
    installed = solvent_bundle_path(data_dir)
    if installed.exists():
        return installed.read_bytes()
    try:
        return build_solvent_bundle_bytes()
    except (FileNotFoundError, OSError, ImportError, ValueError):
        return None


def solvent_catalogue_from_data(data_dir: Path, cfg: Any) -> Any:
    """Return a ``ComponentCatalogue`` for solvents from the volume bundle or local Lapkin table."""
    import inspect

    import pandas as pd

    from gymlab.worlds import components as comp

    installed = solvent_bundle_path(data_dir)
    if installed.exists():
        bundle = json.loads(installed.read_text(encoding="utf-8"))
        descs = tuple(str(d) for d in bundle["descriptors"])
        items = bundle["items"]
        entries = [str(it["entry"]) for it in items]
        z = pd.DataFrame(
            {d: [float(it["z"][j]) for it in items] for j, d in enumerate(descs)},
            index=entries,
        )
        info = pd.DataFrame(
            [
                {
                    "cas": it["cas"],
                    "formula": it["formula"],
                    "smiles": it["smiles"],
                    **it["raw"],
                }
                for it in items
            ],
            index=entries,
        )
        original = {str(o["name"]): str(o["entry"]) for o in bundle["original"]}
        eligible = pd.Series(True, index=z.index)
        reasons = pd.Series("", index=z.index)
        inside = pd.Series([bool(it["inside"]) for it in items], index=z.index)
        extra: dict[str, Any] = {}
        sig = inspect.signature(comp.ComponentCatalogue)
        if "distance" in sig.parameters:
            extra["distance"] = pd.Series(
                [float(it.get("distance", 0.0)) for it in items], index=z.index
            )
        if "pool" in sig.parameters:
            extra["pool"] = tuple(str(p) for p in bundle.get("pool", ()))
        return comp.ComponentCatalogue(
            "solvent", descs, z, info, original, eligible, reasons, inside, **extra
        )
    return comp.solvent_catalogue(cfg)
