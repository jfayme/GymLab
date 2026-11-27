"""Descriptor catalogue v1 (D-075, changes 1 and 6).

    uv run python -m gymlab.descriptors.build_v1

- **Phosphines:** every curated kraken DFT descriptor, reduced to principal-component
  representatives (``pca_select``; 90% of the variance over all 1,558 phosphines). Written to
  ``data/processed/descriptors/phosphines_v1.csv`` (git-ignored, kraken-derived, D-021).
- **Solvents:** Lapkin's library (Amar, Schweidtmann, Deutsch, Cao and Lapkin, *Chem. Sci.*
  2019, 10, 6697-6706, CC BY 3.0, p. 6697; SI workbook): dielectric constant and the
  hydrogen-bond-acceptor area of the COSMO-RS σ-profile, σ > +0.010 e Å⁻² (p. 6700). The full
  library goes to ``data/processed/descriptors/solvents_lapkin_v1.csv`` (git-ignored); the
  catalogue keeps only its own solvents' values, and the scaling is taken over all 458.
- Committed: ``tables/catalogue_v1.yaml``, ``tables/scaling_v1.json``,
  ``tables/shields_levels_v1.csv`` and ``docs/descriptor_catalogue_v1.md``.
Version 0 is left untouched, so version 2 stays reproducible.
"""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import yaml

from gymlab.descriptors.catalogue import TABLES
from gymlab.descriptors.pca_select import curate, representatives
from gymlab.descriptors.scaling import class_scaling, write_scaling

ROOT = Path(__file__).resolve().parents[2]
KRAKEN = ROOT / "data" / "raw" / "kraken" / "descriptors.xlsx"
LAPKIN = ROOT / "external" / "lapkin" / "c9sc01844a2_suppl.xlsx"
OUT = ROOT / "data" / "processed" / "descriptors"
VERSION = "v1"
# the catalogue's solvent entries as Lapkin's workbook names them ('Stenutz name')
LAPKIN_NAMES = {
    "dmac": "N,N-dimethylacetamide", "dmf": "N,N-dimethylformamide",
    "dmso": "dimethyl sulfoxide", "thf": "tetrahydrofuran", "butyl_acetate": "butyl acetate",
    "p_xylene": "1,4-dimethylbenzene", "butyronitrile": "butanenitrile",
    "nmp": "1-methyl-2-pyrrolidinone", "dioxane": "1,4-dioxane",
    "ethyl_acetate": "ethyl acetate", "tert_butanol": "2-methyl-2-propanol",
    "isopropanol": "2-propanol", "dichloroethane": "1,2-dichloroethane",
    "diethyl_ether": "diethyl ether",
}  # fmt: skip


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def phosphines(shields: list[str]) -> tuple[pd.DataFrame, list[str], dict[str, float]]:
    dft = pd.read_excel(KRAKEN, sheet_name="DFT_data")
    dft.index = [f"kraken:{int(i)}" for i in dft["ID"]]
    table = dft.drop(columns=["ID"])
    cur = curate(table, required=shields, max_missing=0.0)
    sel = representatives(cur)
    out = pd.concat([table[["smiles"]], cur[sel.chosen]], axis=1)
    info = {"curated": sel.candidates, "components": sel.components,
            "explained": round(sel.explained, 4), "raw": int(table.shape[1] - 1)}  # fmt: skip
    return out, sel.chosen, info


def lapkin() -> pd.DataFrame:
    x = pd.read_excel(LAPKIN)
    out = pd.DataFrame({
        "name": x["Stenutz name"].astype(str).str.strip(),
        "cas": x["CAS number"].astype(str).str.strip(),
        "dielectric": pd.to_numeric(x["Dielectric constant"], errors="coerce"),
        "hba": pd.to_numeric(x["HBA"], errors="coerce"),
    })  # fmt: skip
    return out.dropna(subset=["dielectric", "hba"]).reset_index(drop=True)


def catalogue_v1(solv: pd.DataFrame) -> tuple[dict[str, object], dict[str, str]]:
    raw = yaml.safe_load((TABLES / "catalogue_v0.yaml").read_text(encoding="utf-8"))
    raw["version"] = VERSION
    raw["sources"]["lapkin2019"] = {
        "citation": "Amar, Y.; Schweidtmann, A. M.; Deutsch, P.; Cao, L.; Lapkin, A. Machine "
        "learning and molecular descriptors enable rational solvent selection in asymmetric "
        "catalysis. Chem. Sci. 2019, 10, 6697-6706 (CC BY 3.0, p. 6697); SI workbook "
        "c9sc01844a2_suppl.xlsx. HBA: area of the COSMO-RS sigma profile above +0.010 e/A^2 "
        "(COSMOtherm, BP-TZVP; p. 6700).",
        "url": "https://doi.org/10.1039/c9sc01844a",
        "retrieved": "2026-11-27",
        "secondary": False,
    }
    cls = raw["classes"]["solvent"]
    cls["descriptors"]["hba"] = {"unit": "A^2 (sigma-profile area)",
                                 "meaning": "COSMO-RS hydrogen-bond acceptor area",
                                 "source": "lapkin2019"}  # fmt: skip
    by_name = {str(n).lower(): row for n, row in solv.set_index("name").iterrows()}
    matched: dict[str, str] = {}
    for key, entry in cls["entries"].items():
        name = LAPKIN_NAMES.get(key, entry.get("name", key)).lower()
        row = by_name.get(name)
        if row is not None:
            entry["hba"] = round(float(row["hba"]), 5)
            matched[key] = str(row["cas"])
    return raw, matched


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(TABLES / "shields_levels_v0.csv", encoding="utf-8") as fh:
        shields = [r["entry"] for r in csv.DictReader(fh) if r["class"] == "phosphine"]
    phos, chosen, info = phosphines(shields)
    phos_path = OUT / "phosphines_v1.csv"
    phos.to_csv(phos_path, lineterminator="\n")
    solv = lapkin()
    solv_path = OUT / "solvents_lapkin_v1.csv"
    solv.to_csv(solv_path, index=False, lineterminator="\n")
    raw, matched = catalogue_v1(solv)
    header = ("# Universal descriptor catalogue, version 1 (D-075): generated by "
              "gymlab.descriptors.build_v1 from catalogue_v0.yaml\n# plus Lapkin's hydrogen-bond "
              "acceptor area for the catalogue's solvents. Do not edit by hand.\n")  # fmt: skip
    (TABLES / "catalogue_v1.yaml").write_text(
        header + yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    shutil.copyfile(TABLES / "shields_levels_v0.csv", TABLES / "shields_levels_v1.csv")
    shutil.copyfile(TABLES / "computed_v0.csv", TABLES / "computed_v1.csv")  # anion volumes
    v0 = json.loads((TABLES / "scaling_v0.json").read_text(encoding="utf-8"))
    from gymlab.descriptors.scaling import read_scaling

    scales = {k: v for k, v in read_scaling(TABLES / "scaling_v0.json").items()
              if k in ("anion", "cation")}  # fmt: skip
    scales["solvent"] = class_scaling(solv, ["dielectric", "hba"])
    scales["phosphine"] = class_scaling(phos, chosen)
    write_scaling(TABLES / "scaling_v1.json", VERSION, scales)
    assert v0["catalogue_version"] == "v0"
    from gymlab.descriptors.lookup import table_sha256

    lines = [
        "# Descriptor catalogue v1", "",
        "Generated by `uv run python -m gymlab.descriptors.build_v1`; do not edit by hand (D-075).",
        "", "## Phosphines: principal-component representatives", "",
        f"- kraken DFT descriptors: {info['raw']}; after curation (complete for the 12 Shields "
        f"ligands and for every phosphine, not constant, not duplicated): {info['curated']}.",
        f"- Components for 90% of the variance over all {len(phos)} phosphines: "
        f"{info['components']} (explained {info['explained']:.1%}).",
        f"- Representatives ({len(chosen)}): one medoid per correlation cluster: "
        + ", ".join(f"`{c}`" for c in chosen) + ".",
        f"- Table: `data/processed/descriptors/phosphines_v1.csv` (git-ignored), SHA-256 "
        f"(line endings normalised) `{table_sha256(phos_path.read_bytes())}`.",
        "", "## Solvents: Lapkin's library", "",
        f"- {len(solv)} solvents with a dielectric constant and an HBA area (scaling over all).",
        f"- Catalogue solvents matched by name: {len(matched)} of "
        f"{len(raw['classes']['solvent']['entries'])} ("  # type: ignore[index]
        + ", ".join(f"{k} {v}" for k, v in sorted(matched.items())) + ").",
        f"- Workbook SHA-256 `{sha256(LAPKIN)}`; full table "
        "`data/processed/descriptors/solvents_lapkin_v1.csv` (git-ignored).", "",
    ]  # fmt: skip
    (ROOT / "docs" / "descriptor_catalogue_v1.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
