"""Build descriptor catalogue v0 (P0.4).

    uv run python -m gymlab.descriptors.build

Outputs:
- ``tables/computed_v0.csv`` (committed): anion volumes computed with RDKit;
- ``tables/shields_levels_v0.csv`` (committed): each Shields level -> catalogue entries;
- ``tables/scaling_v0.json`` (committed): catalogue-wide median and IQR per class;
- ``data/processed/descriptors/phosphines_v0.csv`` (git-ignored; kraken-derived, D-021);
- ``docs/descriptor_catalogue_v0.md`` (committed): the generated catalogue report.

Uses descriptor values only; no reaction outcome is read.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import pandas as pd
import rdkit
from rdkit import Chem
from rdkit.Chem import AllChem

from gymlab.descriptors.catalogue import (
    KRAKEN_SOURCE,
    PHOSPHINE_DESCRIPTORS,
    TABLES,
    Catalogue,
    load_catalogue,
    phosphine_table,
)
from gymlab.descriptors.identity import Identity
from gymlab.descriptors.scaling import Scale, class_scaling, write_scaling

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
SEED = 20261125
VOLUME_METHOD = (
    f"RDKit {rdkit.__version__}: AddHs, ETKDGv3 embedding (randomSeed={SEED}), MMFF94 "
    "optimisation (UFF if MMFF lacks parameters), AllChem.ComputeMolVolume(gridSpacing=0.2, "
    "boxMargin=2.0); van der Waals volume of the isolated anion"
)

# Shields levels -> catalogue entries. Ligands are matched by identity to kraken (below).
SHIELDS_BASES = {
    "KOAc": ("acetate", "k"),
    "KOPiv": ("pivalate", "k"),
    "CsOAc": ("acetate", "cs"),
    "CsOPiv": ("pivalate", "cs"),
}
SHIELDS_SOLVENTS = {
    "BuOAc": "butyl_acetate",
    "p-Xylene": "p_xylene",
    "BuCN": "butyronitrile",
    "DMAc": "dmac",
}
SCALED = {
    "solvent": ["dielectric", "kt_alpha", "kt_beta", "kt_pistar", "et30"],
    "anion": ["pka_water", "anion_volume"],
    "cation": ["cation_radius"],
}


def anion_volume(smiles: str) -> tuple[float, str]:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = SEED
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise RuntimeError(f"embedding failed for {smiles}")
    field = "none"
    if mol.GetNumAtoms() > 1:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
            field = "MMFF94"
        else:
            AllChem.UFFOptimizeMolecule(mol, maxIters=2000)
            field = "UFF"
    volume = AllChem.ComputeMolVolume(mol, gridSpacing=0.2, boxMargin=2.0)
    return round(float(volume), 2), field


def build_computed(cat: Catalogue, out: Path) -> pd.DataFrame:
    rows = []
    for key, entry in cat.classes["anion"].entries.items():
        assert entry.smiles is not None
        volume, field = anion_volume(entry.smiles)
        rows.append(
            {
                "class": "anion",
                "entry": key,
                "descriptor": "anion_volume",
                "value": volume,
                "unit": "angstrom^3",
                "method": VOLUME_METHOD,
                "force_field": field,
            }
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(out, index=False, lineterminator="\n")
    return frame


def shields_ligand_map(phos: pd.DataFrame) -> dict[str, str]:
    ligands = pd.read_csv(RAW / "shields" / "ligand-list.csv")
    index: dict[str, list[str]] = {}
    for key, smi in phos["smiles"].items():
        try:
            index.setdefault(Identity.from_smiles(str(smi)).canonical_flat, []).append(str(key))
        except ValueError:
            continue
    mapping = {}
    for name, smi in zip(ligands["Ligand"], ligands["Ligand_SMILES"], strict=True):
        hits = index.get(Identity.from_smiles(smi).canonical_flat, [])
        if len(hits) != 1:
            raise ValueError(f"ligand {name}: expected one kraken match, found {hits}")
        mapping[str(name)] = hits[0]
    return mapping


def write_levels(path: Path, ligand_map: dict[str, str]) -> None:
    rows = [("ligand", lig, "phosphine", kid) for lig, kid in ligand_map.items()]
    for base, (anion, cation) in SHIELDS_BASES.items():
        rows += [("base", base, "anion", anion), ("base", base, "cation", cation)]
    rows += [("solvent", s, "solvent", e) for s, e in SHIELDS_SOLVENTS.items()]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["factor", "level", "class", "entry"])
        writer.writerows(rows)


def correlations(table: pd.DataFrame, descriptors: list[str]) -> pd.DataFrame:
    numeric = table[descriptors].apply(pd.to_numeric, errors="coerce")
    result: pd.DataFrame = numeric.corr(method="pearson").round(2)
    return result


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    cat = load_catalogue()
    computed = build_computed(cat, TABLES / "computed_v0.csv")

    kraken_xlsx = RAW / "kraken" / "descriptors.xlsx"
    phos = phosphine_table(kraken_xlsx)
    out_dir = ROOT / "data" / "processed" / "descriptors"
    out_dir.mkdir(parents=True, exist_ok=True)
    phos_path = out_dir / "phosphines_v0.csv"
    phos.to_csv(phos_path, lineterminator="\n")

    ligand_map = shields_ligand_map(phos)
    write_levels(TABLES / "shields_levels_v0.csv", ligand_map)

    tables = {cls: cat.wide(cls) for cls in SCALED}
    vol = computed.set_index("entry")["value"]
    tables["anion"]["anion_volume"] = vol
    tables["phosphine"] = phos
    scaled = dict(SCALED, phosphine=[d.name for d in PHOSPHINE_DESCRIPTORS])
    scaling = {cls: class_scaling(tables[cls], ds) for cls, ds in scaled.items()}
    write_scaling(TABLES / "scaling_v0.json", cat.version, scaling)

    corr = {cls: correlations(tables[cls], ds) for cls, ds in scaled.items()}
    report = render_report(cat, scaling, corr, ligand_map, computed, phos, _sha256(phos_path))
    (ROOT / "docs" / "descriptor_catalogue_v0.md").write_text(report, encoding="utf-8")
    print(f"catalogue {cat.version}: {len(phos)} phosphines; scaling and report written")
    return 0


def _fmt(x: float) -> str:
    return f"{x:.4g}"


def _md_table(frame: pd.DataFrame) -> str:
    header = "| | " + " | ".join(map(str, frame.columns)) + " |"
    rule = "| --- |" + " --- |" * len(frame.columns)
    body = [
        f"| {idx} | " + " | ".join("" if pd.isna(v) else f"{v:+.2f}" for v in row) + " |"
        for idx, row in zip(frame.index, frame.to_numpy(), strict=True)
    ]
    return "\n".join([header, rule, *body])


def render_report(
    cat: Catalogue,
    scaling: dict[str, dict[str, Scale]],
    corr: dict[str, pd.DataFrame],
    ligand_map: dict[str, str],
    computed: pd.DataFrame,
    phos: pd.DataFrame,
    phos_sha: str,
) -> str:
    lines = [
        f"# Descriptor catalogue {cat.version}",
        "",
        "Generated by `uv run python -m gymlab.descriptors.build` (P0.4); do not edit by hand.",
        "The tabulated values, each with its source, are in "
        "[catalogue_v0.yaml](../gymlab/descriptors/tables/catalogue_v0.yaml). Computed values "
        "are in [computed_v0.csv](../gymlab/descriptors/tables/computed_v0.csv), and the "
        "scaling statistics in [scaling_v0.json](../gymlab/descriptors/tables/scaling_v0.json). "
        "No reaction outcome was read to build it.",
        "",
        "## Classes",
        "",
        "| Class | Entries | Descriptors | Scaled |",
        "| --- | --- | --- | --- |",
        f"| phosphine (kraken DFT) | {len(phos)} | "
        + ", ".join(d.name for d in PHOSPHINE_DESCRIPTORS)
        + " | yes |",
    ]
    for cname, cclass in cat.classes.items():
        ds = list(cclass.descriptors) + (["anion_volume"] if cname == "anion" else [])
        lines.append(
            f"| {cname} | {len(cclass.entries)} | {', '.join(ds)} | "
            f"{'yes' if cname in scaling else 'no'} |"
        )
    lines += [
        "",
        "## Phosphines (from kraken)",
        "",
        f"Source: {KRAKEN_SOURCE}. Built table (git-ignored, D-021): "
        f"`data/processed/descriptors/phosphines_v0.csv`, SHA-256 `{phos_sha}`.",
        "",
        "| Descriptor | kraken column (sheet) | Unit | Meaning | Level |",
        "| --- | --- | --- | --- | --- |",
    ]
    for d in PHOSPHINE_DESCRIPTORS:
        col = d.column + (" ÷ 1.8" if d.scale != 1.0 else "")
        lines.append(f"| {d.name} | `{col}` ({d.sheet}) | {d.unit} | {d.meaning} | {d.level} |")
    lines += [
        "",
        "Mixing rule (plan, Section 4.2, rule 5): `cone_angle` is xTB-level for every "
        "entry, while the other phosphine descriptors are DFT-level for every entry. Each "
        "descriptor is consistent across the class.",
        "",
        "### Shields ligands in kraken",
        "",
        "Matched on constitution (canonical SMILES without stereochemistry, checked by "
        "InChIKey) with `gymlab.descriptors.identity`: **12 of 12 covered**.",
        "",
        "| Shields ligand | kraken entry |",
        "| --- | --- |",
    ]
    lines += [f"| {lig} | {kid} |" for lig, kid in ligand_map.items()]
    lines += [
        "",
        "Extended test-set ligands: P(Ph)₂Cy is kraken:162 and Cy-JohnPhos is kraken:5 "
        "(docs/data_cards/shields_extended.md). Because kraken covers all 12, no xTB "
        "correction is needed for the Shields world. The correction plan for ligands "
        "outside kraken is in [descriptor_note_shields.md](descriptor_note_shields.md).",
        "",
    ]
    lines += [
        "## Anion volumes (computed)",
        "",
        f"Method: {VOLUME_METHOD}.",
        "",
        "| Anion | Volume (Å³) | Force field |",
        "| --- | --- | --- |",
    ]
    for _, r in computed.iterrows():
        lines.append(f"| {r['entry']} | {r['value']} | {r['force_field']} |")
    lines += [
        "",
        "## Scaling statistics (catalogue-wide; plan, Section 4.3)",
        "",
        "z = (x − median) / IQR over all entries of the class with a value.",
        "",
        "| Class | Descriptor | n | Median | Q25 | Q75 | IQR |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for cname, scales in scaling.items():
        for dname, sc in scales.items():
            lines.append(
                f"| {cname} | {dname} | {sc.n} | {_fmt(sc.median)} | {_fmt(sc.q25)} | "
                f"{_fmt(sc.q75)} | {_fmt(sc.iqr)} |"
            )
    lines += [
        "",
        "## Correlations within each class (Pearson, over catalogue entries)",
        "",
        "For rule 4 of Section 4.2 (keep one of any pair with |r| > 0.8). Descriptor values only.",
        "",
    ]
    for cname, c in corr.items():
        lines += [f"**{cname}**", "", _md_table(c), ""]
        high = [
            (a, b, c.loc[a, b])
            for i, a in enumerate(c.index)
            for b in c.columns[i + 1 :]
            if abs(c.loc[a, b]) > 0.8
        ]
        lines += [
            "Pairs with |r| > 0.8: "
            + (", ".join(f"{a}–{b} ({v:+.2f})" for a, b, v in high) or "none"),
            "",
        ]
    lines += [
        "## Sources",
        "",
        "| Key | Citation | URL | Retrieved | Secondary |",
        "| --- | --- | --- | --- | --- |",
    ]
    for key, src in cat.sources.items():
        lines.append(
            f"| {key} | {src.citation} | {src.url or '—'} | {src.retrieved or '—'} | "
            f"{'yes' if src.secondary else 'no'} |"
        )
    lines += [
        "",
        "## Limits of v0",
        "",
        "- Most tabulated values come from **secondary compilations** (stenutz.eu, the "
        "Williams pKa compilation, PubChem/HSDB, Wikipedia's transcription of Shannon). "
        "They are flagged `secondary` above. The stenutz pages name no primary reference "
        "and no temperature.",
        "- Not in v0: solvent dipole moment, boiling point and molar volume; pKa in DMSO "
        "(the Bordwell compilation PDF did not yield parseable text); the general "
        "organic-molecule class (no world uses it yet).",
        "- Kamlet–Taft values are missing for 2-MeTHF and MTBE (not in the source table).",
        "- Open values: PVP molar mass (grade not stated by Burger et al.); speciation of "
        "the dyes and of silicate at the working pH; dye absorptivity over the lamp "
        "spectrum (Phase 2).",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
