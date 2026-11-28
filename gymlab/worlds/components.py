"""New solvents and bases in a world (PI, D-093): the ligand swap's mechanism for the other two
components of the Shields chemistry.

    uv run python -m gymlab.worlds.components fetch-solvents   # SMILES from PubChem, once
    uv run python -m gymlab.worlds.components summary

A world can take other solvents and bases than the four of each in the Shields data. As with
kraken ligands (D-070), the model sees a level only through its descriptors and its own
structured residual: kept levels keep theirs, and a new level draws its own, and its pair
effects with the other components, at the world's scale (``ligands.swap_residuals``).

**Solvents** come from Lapkin's library (458 solvents; Amar et al., Chem. Sci. 2019, 10, 6697):
dielectric constant and HBA, the model's solvent descriptors (D-075), standardised with the same
scaling as the Shields solvents. A solvent is *eligible* only if it keeps the reaction's
mechanism, judged against the four Shields solvents and by structure (SMILES from PubChem by CAS
number, accepted only if their formula matches Lapkin's):

- aprotic: Lapkin's HBD area at most the Shields solvents' largest (butyronitrile), and no O-H
  or N-H;
- boiling point at least the Shields solvents' lowest (butyronitrile, 118 °C), melting point at
  most 25 °C;
- elements C, H, N, O and F only: no second carbon-halogen bond for oxidative addition (the
  aryl bromide's rule, D-088), no S or P to bind Pd;
- nitrogen only in nitriles and amides (ureas and lactams included), not in amines, pyridines,
  anilines, nitro groups, isocyanates or cyanamides, which bind Pd or react;
- no non-aromatic C=C or C#C (Heck arylation, Pd binding), aldehyde, anhydride, epoxide, or
  1,3-dicarbonyl with an acidic C-H (it binds Pd as acac and takes the base).

**Bases** are alkali-metal alkanoates: acetate, propanoate, isobutyrate and pivalate with Li,
Na, K, Rb and Cs, from the catalogue's anion class (computed anion volume) and cation class
(Shannon radius). The Shields bases are two of these anions with K and Cs. Excluded, because
they change the mechanism or fall outside what the model's descriptors describe:
- formate: a hydride donor;
- benzoate: an aromatic carboxylate, whose pKa (4.20) leaves the Shields range (4.76 to 5.03),
  so its volume no longer tracks its basicity;
- trifluoroacetate: pKa 0.23;
- the inorganic anions (carbonate, phosphates, fluoride): other stoichiometry and speciation;
- Mg, Ca and Ag: divalent, or a halide scavenger.

The pKa in water is kept with each base, but it is not a model descriptor. The Shields bases
span pKa 4.76 to 5.03 only, so no pKa effect can be fitted; one would be an invented effect, as
the substrates' (D-089).

*Inside* means within the convex hull of the four Shields levels in the model's standardised
descriptors (two descriptors and four levels, as v0's ligand hull, D-070); outside, the model
extrapolates.

**The pool** (PI, D-094: few new levels, close to the domain, still varied). A world may use
only the Shields levels and a fixed pool of new ones:
- solvents: inside the hull; each candidate is assigned to its nearest Shields solvent, and
  each Shields solvent keeps its POOL_PER_LEVEL closest, within the Shields solvents' typical
  (median leave-one-out) spacing;
- bases: inside the hull and one substitution from a Shields base, the cation or the anion
  changed but not both (the Shields bases are a 2 x 2 grid whose two spacings differ threefold,
  so one distance cannot judge both directions).
"""

from __future__ import annotations

import argparse
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gymlab.config import ChemistryConfig
from gymlab.worlds.design import DesignEncoder
from gymlab.worlds.params import WorldParams

ROOT = Path(__file__).resolve().parents[2]
LAPKIN = ROOT / "external" / "lapkin" / "c9sc01844a2_suppl.xlsx"
LAPKIN_SHA256 = "a362cc2af3f8332767b93feaf8645b6d9ee2330157828176570a2dd1f4e707d2"
SOLVENT_SMILES = ROOT / "data" / "processed" / "descriptors" / "solvents_lapkin_smiles_v1.csv"
SHIELDS_SOLVENT_CAS = (
    "123-86-4",
    "106-42-3",
    "109-74-0",
    "127-19-5",
)  # BuOAc, p-xylene, BuCN, DMAc
ALKANOATES = {"acetate": "OAc", "propanoate": "O2CEt", "isobutyrate": "O2CiPr", "pivalate": "OPiv"}
ALKALI = {"li": "Li", "na": "Na", "k": "K", "rb": "Rb", "cs": "Cs"}
SOLVENT_ELEMENTS = {"C", "H", "N", "O", "F"}
SOLVENT_MELT_MAX = 25.0  # degrees C: liquid at room temperature
# patterns that change the mechanism (see the module text); nitrogen is checked separately
SOLVENT_FORBIDDEN = {
    "O-H or N-H": "[OX2H,#7;!H0]",
    "C=C": "[CX3]=[CX3]",
    "C#C": "[CX2]#[CX2]",
    "aldehyde": "[CX3H1](=O)[#6]",
    "anhydride": "C(=O)OC(=O)",
    "epoxide": "C1OC1",
    "1,3-dicarbonyl": "[CX3](=O)[CX4;!H0][CX3](=O)",  # binds Pd (acac), acidic C-H takes the base
}
NITROGEN_ALLOWED = ("[NX1]#[CX2]", "[NX3][CX3]=[OX1]")  # nitrile; amide, urea, lactam
MIN_LEVELS, MAX_LEVELS = 2, 12
POOL_PER_LEVEL = 2  # new solvents kept per Shields solvent (D-094)
_CACHE: dict[tuple[str, str, str], ComponentCatalogue] = {}


@dataclass(frozen=True)
class ComponentCatalogue:
    factor: str
    descriptors: tuple[str, ...]
    z: pd.DataFrame  # name -> the model's standardised descriptors
    info: pd.DataFrame  # name -> details (smiles, raw values, pKa, ...)
    original: dict[str, str]  # the configuration's level name -> catalogue name
    eligible: pd.Series  # name -> keeps the mechanism (the module's rules)
    reasons: pd.Series  # name -> why it is not eligible ("" if it is)
    inside: pd.Series  # name -> within the Shields levels' hull
    distance: pd.Series  # name -> distance to the nearest Shields level, standardised
    pool: tuple[str, ...] = ()  # the new levels a world may use (D-094)

    def name_of(self, entry: str) -> str:
        """The level name: the configuration's own for an original level, else the entry."""
        back = {e: n for n, e in self.original.items()}
        return back.get(entry, entry)

    def entry_of(self, name: str) -> str:
        return self.original.get(name, name)


def inside_hull(points: np.ndarray, reference: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Whether each point lies in the convex hull of ``reference`` (boundary included)."""
    from scipy.spatial import Delaunay

    return np.asarray(Delaunay(reference).find_simplex(points, tol=tol) >= 0)


def solvent_problems(smiles: str) -> list[str]:
    """Why a solvent would change the mechanism, from its structure ([] if it would not)."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return ["no structure"]
    out = []
    elements = {a.GetSymbol() for a in Chem.AddHs(mol).GetAtoms()}
    if not elements <= SOLVENT_ELEMENTS:
        out.append("elements " + ", ".join(sorted(elements - SOLVENT_ELEMENTS)))
    for label, smarts in SOLVENT_FORBIDDEN.items():
        if mol.HasSubstructMatch(Chem.MolFromSmarts(smarts)):
            out.append(label)
    nitrogen = {a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "N"}
    allowed = {
        m[0] for s in NITROGEN_ALLOWED for m in mol.GetSubstructMatches(Chem.MolFromSmarts(s))
    }
    if nitrogen - allowed:
        out.append("nitrogen other than nitrile or amide")
    return out


def _formula(smiles: str) -> str:
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return CalcMolFormula(mol) if mol is not None else ""


def _lapkin() -> pd.DataFrame:
    data = LAPKIN.read_bytes()
    if hashlib.sha256(data).hexdigest() != LAPKIN_SHA256:
        raise ValueError(f"{LAPKIN} does not match the SHA-256 in docs/data_cards/lapkin.md")
    x = pd.read_excel(LAPKIN)
    x.columns = [re.sub(r"[^\x20-\x7e]", "", str(c)).strip() for c in x.columns]
    bp = next(c for c in x.columns if c.startswith("Boiling"))
    mp = next(c for c in x.columns if c.startswith("Melting"))
    out = pd.DataFrame({
        "name": x["Stenutz name"].astype(str).str.strip(),
        "cas": x["CAS number"].astype(str).str.strip(),
        "formula": x["Formula"].astype(str).str.replace(" ", ""),
        "dielectric": pd.to_numeric(x["Dielectric constant"], errors="coerce"),
        "hba": pd.to_numeric(x["HBA"], errors="coerce"),
        "hbd": pd.to_numeric(x["HBD"], errors="coerce"),
        "boiling_point": pd.to_numeric(x[bp], errors="coerce"),
        "melting_point": pd.to_numeric(x[mp], errors="coerce"),
    })  # fmt: skip
    return out.dropna(subset=["dielectric", "hba"]).drop_duplicates("name").set_index("name")


def _z(table: pd.DataFrame, cls: str, descriptors: tuple[str, ...], version: str) -> pd.DataFrame:
    from gymlab.descriptors.catalogue import TABLES
    from gymlab.descriptors.scaling import read_scaling, standardise

    scale: dict[str, Any] = read_scaling(TABLES / f"scaling_{version}.json")[cls]
    return pd.DataFrame({d: [standardise(float(v), scale[d]) for v in table[d]]
                         for d in descriptors}, index=table.index)  # fmt: skip


def _levels(config: ChemistryConfig, factor: str) -> list[str]:
    return [str(x) for x in (config.factors[factor].levels or [])]  # type: ignore[union-attr]


def _descriptors(config: ChemistryConfig, factor: str) -> tuple[str, ...]:
    return tuple(str(d) for d in (config.factors[factor].descriptors or ()))


def solvent_catalogue(config: ChemistryConfig) -> ComponentCatalogue:
    """Lapkin's solvents in the model's solvent descriptors, with eligibility and the hull."""
    key = (config.chemistry, config.catalogue, "solvent")
    if key not in _CACHE:
        _CACHE[key] = _solvent_catalogue(config)
    return _CACHE[key]


def _solvent_catalogue(config: ChemistryConfig) -> ComponentCatalogue:
    factor = "solvent"
    descriptors = _descriptors(config, factor)
    lap = _lapkin()
    if not SOLVENT_SMILES.exists():
        raise FileNotFoundError(f"{SOLVENT_SMILES} missing: run "
                                "python -m gymlab.worlds.components fetch-solvents")  # fmt: skip
    smiles = pd.read_csv(SOLVENT_SMILES).fillna("").drop_duplicates("name").set_index("name")
    lap["smiles"] = smiles["smiles"].reindex(lap.index).fillna("")
    by_cas = {c: n for n, c in lap["cas"].items()}
    original = dict(zip(_levels(config, factor), [str(by_cas[c]) for c in SHIELDS_SOLVENT_CAS],
                        strict=True))  # fmt: skip
    ref = lap.loc[list(original.values())]
    hbd_max, bp_min = float(ref["hbd"].max()), float(ref["boiling_point"].min())
    reasons = {}
    for name, row in lap.iterrows():
        why = []
        if not row["hbd"] <= hbd_max:
            why.append("protic (HBD)")
        if not row["boiling_point"] >= bp_min:
            why.append(f"boils below {bp_min:g} C")
        if not row["melting_point"] <= SOLVENT_MELT_MAX:
            why.append("solid at 25 C")
        extra = set(re.findall(r"[A-Z][a-z]?", row["formula"])) - SOLVENT_ELEMENTS
        if extra:  # from Lapkin's formula, so a solvent never fetched gets its true reason
            why.append("elements " + ", ".join(sorted(extra)))
        if not why:  # structure only for those that pass the data (the SMILES fetched)
            why += solvent_problems(row["smiles"])
            if row["smiles"] and _formula(row["smiles"]) != row["formula"]:
                why.append("PubChem structure does not match Lapkin's formula")
        reasons[name] = "; ".join(why)
    reason = pd.Series(reasons)
    z = _z(lap, factor, descriptors, config.catalogue)
    inside = pd.Series(inside_hull(z.to_numpy(), z.loc[ref.index].to_numpy()), index=z.index)
    distance, nearest = _nearest(z, list(ref.index))
    candidates = [n for n in z.index if reason[n] == "" and inside[n] and n not in ref.index]
    limit = _typical_spacing(z.loc[ref.index].to_numpy())
    pool: list[str] = []
    for level in ref.index:  # each Shields solvent keeps its closest few
        mine = sorted((n for n in candidates if nearest[n] == level and distance[n] <= limit),
                      key=lambda n: (distance[n], n))  # fmt: skip
        pool += mine[:POOL_PER_LEVEL]
    return ComponentCatalogue(factor, descriptors, z, lap, original, reason == "", reason, inside,
                              distance, tuple(pool))  # fmt: skip


def base_catalogue(config: ChemistryConfig) -> ComponentCatalogue:
    """Alkali-metal alkanoates in the model's base descriptors, with the hull."""
    key = (config.chemistry, config.catalogue, "base")
    if key not in _CACHE:
        _CACHE[key] = _base_catalogue(config)
    return _CACHE[key]


def _base_catalogue(config: ChemistryConfig) -> ComponentCatalogue:
    from gymlab.descriptors.lookup import _class_values

    factor = "base"
    descriptors = _descriptors(config, factor)
    anions = _class_values("anion", config.catalogue)
    cations = _class_values("cation", config.catalogue)
    volume = anions["anion_volume"].astype(float).to_dict()
    pka = anions["pka_water"].astype(float).to_dict()
    radius = cations["cation_radius"].astype(float).to_dict()
    rows = []
    for anion, abbr in ALKANOATES.items():
        for cation, symbol in ALKALI.items():
            rows.append({"name": f"{symbol}{abbr}", "anion": anion, "cation": cation,
                         "anion_volume": volume[anion], "cation_radius": radius[cation],
                         "pka_water": pka[anion]})  # fmt: skip
    info = pd.DataFrame(rows).set_index("name")
    z = pd.concat([_z(info[["anion_volume"]], "anion", ("anion_volume",), config.catalogue),
                   _z(info[["cation_radius"]], "cation", ("cation_radius",), config.catalogue)],
                  axis=1)[list(descriptors)]  # fmt: skip
    levels = _levels(config, factor)
    original = {n: n for n in levels}
    inside = pd.Series(inside_hull(z.to_numpy(), z.loc[levels].to_numpy()), index=z.index)
    eligible = pd.Series(True, index=z.index)
    distance, _ = _nearest(z, levels)
    shields = info.loc[levels]
    pool = tuple(n for n in z.index if n not in levels and inside[n]
                 and (info.loc[n, "anion"] in set(shields["anion"])
                      or info.loc[n, "cation"] in set(shields["cation"])))  # fmt: skip
    return ComponentCatalogue(factor, descriptors, z, info, original, eligible,
                              pd.Series("", index=z.index), inside, distance, pool)  # fmt: skip


def _nearest(z: pd.DataFrame, ref: list[str]) -> tuple[pd.Series, pd.Series]:
    """Each entry's distance to its nearest reference level, and which level that is."""
    r = z.loc[ref].to_numpy(dtype=float)
    d = np.sqrt(((z.to_numpy(dtype=float)[:, None, :] - r[None]) ** 2).sum(-1))
    return (pd.Series(d.min(1), index=z.index),
            pd.Series([ref[i] for i in d.argmin(1)], index=z.index))  # fmt: skip


def _typical_spacing(ref: np.ndarray) -> float:
    """The reference levels' median leave-one-out nearest-neighbour distance (as D-086)."""
    d = np.sqrt(((ref[:, None, :] - ref[None]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(1)))


def catalogue_for(config: ChemistryConfig, factor: str) -> ComponentCatalogue:
    if factor == "solvent":
        return solvent_catalogue(config)
    if factor == "base":
        return base_catalogue(config)
    raise ValueError(f"no catalogue of new levels for {factor!r} (ligands: worlds.ligands)")


def check_names(cat: ComponentCatalogue, names: list[str]) -> list[str]:
    """A level set a world accepts: known, eligible, no repeats, 2 to 12."""
    names = [n.strip() for n in names if n.strip()]
    if not MIN_LEVELS <= len(names) <= MAX_LEVELS:
        raise ValueError(f"choose {MIN_LEVELS} to {MAX_LEVELS} levels, got {len(names)}")
    if len(set(names)) != len(names):
        raise ValueError("a level appears twice")
    unknown = [n for n in names if cat.entry_of(n) not in cat.z.index]
    if unknown:
        raise ValueError(f"not in the {cat.factor} catalogue: {unknown[:5]}")
    barred = [n for n in names if not cat.eligible[cat.entry_of(n)]]
    if barred:
        raise ValueError(f"would change the mechanism: {barred[:5]} "
                         f"({cat.reasons[cat.entry_of(barred[0])]})")  # fmt: skip
    away = [n for n in names if n not in cat.original and n not in cat.pool]
    if away:
        raise ValueError(f"outside the {cat.factor} pool near the Shields levels (D-094): "
                         f"{away[:5]}; the pool is {list(cat.pool)}")  # fmt: skip
    return names


def component_world(config: ChemistryConfig, encoder: DesignEncoder, params: WorldParams,
                    factor: str, names: list[str], seed: int,
                    cat: ComponentCatalogue | None = None
                    ) -> tuple[ChemistryConfig, DesignEncoder, WorldParams]:  # fmt: skip
    """``params``'s world with its ``factor`` levels replaced by ``names``: the configuration's
    own names for kept levels, catalogue names for new ones (D-093)."""
    from gymlab.worlds.design import component_levels
    from gymlab.worlds.ligands import swap_residuals

    cat = catalogue_for(config, factor) if cat is None else cat
    names = check_names(cat, names)
    old = component_levels(config)[factor]
    factors = dict(config.factors)
    factors[factor] = factors[factor].model_copy(update={"levels": names})
    cfg = config.model_copy(update={"factors": factors})
    z_old = encoder.z_tables[factor]
    rows = [z_old.loc[n] if n in old else cat.z.loc[cat.entry_of(n), list(cat.descriptors)]
            for n in names]  # fmt: skip
    z_tables = dict(encoder.z_tables)
    z_tables[factor] = pd.DataFrame(rows).set_axis(names)
    enc = DesignEncoder(cfg, z_tables, c_ref=encoder.c_ref, t_ref=encoder.t_ref)
    return cfg, enc, swap_residuals(params, factor, old, names, names, seed)


def fetch_solvent_smiles() -> Path:
    """SMILES from PubChem by CAS number for the Lapkin solvents that pass the data filters
    (HBD, boiling and melting points, elements), written to SOLVENT_SMILES (git-ignored). Only
    CAS numbers are sent. The table's SHA-256 goes in the Lapkin data card."""
    import json
    import time
    import urllib.parse
    import urllib.request

    lap = _lapkin()
    ref = lap[lap["cas"].isin(SHIELDS_SOLVENT_CAS)]
    elements = lap["formula"].map(lambda f: set(re.findall(r"[A-Z][a-z]?", f)))
    keep = (elements.map(lambda e: e <= SOLVENT_ELEMENTS | {"Cl"})
            & (lap["hbd"] <= ref["hbd"].max())
            & (lap["boiling_point"] >= ref["boiling_point"].min())
            & (lap["melting_point"] <= SOLVENT_MELT_MAX))  # fmt: skip
    rows = []
    for name, cas in lap.loc[keep, "cas"].items():
        url = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
               f"{urllib.parse.quote(cas)}/property/IsomericSMILES/JSON")  # fmt: skip
        smi = ""
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "gymlab-descriptor-build"})
            with urllib.request.urlopen(req, timeout=20) as r:
                props = json.load(r)["PropertyTable"]["Properties"][0]
                smi = props.get("IsomericSMILES") or props.get("SMILES") or ""
        except Exception:  # not found (some CAS numbers lost their leading zeros): no structure
            smi = ""
        rows.append({"cas": cas, "name": name, "smiles": smi})
        time.sleep(0.25)  # PubChem asks for at most five requests a second
    SOLVENT_SMILES.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(SOLVENT_SMILES, index=False, lineterminator="\n")
    return SOLVENT_SMILES


def main(argv: list[str] | None = None) -> int:
    from gymlab.config import load_config

    parser = argparse.ArgumentParser(prog="python -m gymlab.worlds.components")
    parser.add_argument("command", choices=("fetch-solvents", "summary"))
    args = parser.parse_args(argv)
    if args.command == "fetch-solvents":
        print(fetch_solvent_smiles())
        return 0
    cfg = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")
    for factor in ("solvent", "base"):
        cat = catalogue_for(cfg, factor)
        new = [n for n in cat.z.index if n not in cat.original.values()]
        ok = [n for n in new if cat.eligible[n]]
        print(
            f"{factor}: {len(cat.z)} in the catalogue, {len(ok)} eligible new levels, "
            f"{sum(bool(cat.inside[n]) for n in ok)} of them inside the Shields hull; "
            f"pool ({len(cat.pool)}): "
            + ", ".join(f"{n} ({cat.distance[n]:.2f})" for n in cat.pool)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
