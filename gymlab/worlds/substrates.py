"""Substrate analogues: the substrate dial, an invented layer (D-072).

    uv run python -m gymlab.worlds.substrates build shields_direct_arylation   # needs RDKit

The calibration data have one substrate pair, so the model has learnt nothing about substrates.
The dial replaces them with real analogues, less similar to the originals as it rises, so that a
language-model agent cannot recognise the published reaction (plan, R4). What the analogues do
to the rates is invented, drawn from priors, and recorded in the world's layer:

- each role (aryl bromide, heteroarene, ...) has two computed descriptors at its reacting atom,
  standardised over the analogue library (median and IQR): the Gasteiger charge (electronic)
  and the heavy atoms of the substituents next to it (steric);
- turnover shifts by Σ b·Δd over the roles' descriptors (b ~ Normal(0, B_SD)), plus a residual
  that grows with dissimilarity, Normal(0, RE_SD·(1 − T̄)); the side reaction gets its own,
  smaller residual, so selectivity changes too;
- the first role's steric change couples to a catalyst descriptor, the spec's ``couples_to``
  (ligand bulk for Shields; D-077) or else the catalyst component's first descriptor
  (c ~ Normal(0, C_SD)), so the best ligand can move with the substrate.

Analogues come from up to two edits of each original: a substituent added to an aromatic C-H,
or a substituent branch replaced or removed, never touching the SMARTS atoms with a map number.
The reaction SMARTS must then match exactly once and no forbidden pattern may occur. The
library is generated offline with RDKit and committed (it is GymLab's own enumeration); the
website reads it without RDKit.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "configs" / "chemistry" / "substrates"
B_SD, C_SD, RE_SD, SIDE_SD = 0.5, 0.4, 1.0, 0.5  # invented effect sizes, in ln k (D-072)
T_CLOSE, T_FAR, BAND, MIN_CHOICES = 0.60, 0.35, 0.05, 3  # Tanimoto targets of the dial
DESCRIPTORS = ("electronic", "steric")


def spec(chemistry: str) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load((FOLDER / f"{chemistry}.yaml").read_text("utf-8"))
    return data


def library_path(chemistry: str) -> Path:
    return FOLDER / f"{chemistry}_library.csv"


def available(chemistry: str) -> bool:
    return library_path(chemistry).exists()


@lru_cache(maxsize=4)
def library(chemistry: str) -> pd.DataFrame:
    """role, smiles, similarity, the two raw descriptors and their standardised values."""
    return pd.read_csv(library_path(chemistry))


def target_similarity(dial: float) -> float:
    """Dial 0 keeps the originals; above it, analogues from T_CLOSE (just above 0) down to
    T_FAR (at 1), Morgan radius-2 Tanimoto similarity to the original."""
    return T_CLOSE - (T_CLOSE - T_FAR) * float(dial)


def choose(lib: pd.DataFrame, role: str, dial: float, rng: np.random.Generator) -> pd.Series:
    """One analogue of ``role`` near the dial's target similarity (seeded)."""
    rows = lib[(lib["role"] == role) & (lib["similarity"] < 1.0)]
    t = target_similarity(dial)
    near = rows[(rows["similarity"] - t).abs() <= BAND]
    if len(near) < MIN_CHOICES:
        near = rows.iloc[np.argsort((rows["similarity"] - t).abs().to_numpy())[:MIN_CHOICES]]
    return near.iloc[int(rng.integers(len(near)))]


def apply_substrate(params: Any, pool: Any, dial: float, seed: int,
                    config: Any) -> tuple[Any, dict[str, Any]]:  # fmt: skip
    """The world with analogue substrates: shifted rate constants and the layer record."""
    from dataclasses import replace

    from gymlab.worlds.params import SubstrateShift

    chem = config.chemistry
    sp, lib = spec(chem), library(chem)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5B5]))
    roles = list(sp["roles"])
    picked = {r: choose(lib, r, dial, rng) for r in roles}
    originals = {r: lib[(lib["role"] == r) & (lib["similarity"] >= 1.0)].iloc[0] for r in roles}
    n_proc = len(params.processes)
    cat, side = params.process_index("cat"), params.process_index("side")
    delta = np.zeros(n_proc)
    effects: dict[str, float] = {}
    for r in roles:
        for d in DESCRIPTORS:
            b = float(rng.normal(0.0, B_SD))
            change = float(picked[r][f"z_{d}"] - originals[r][f"z_{d}"])
            delta[cat] += b * change
            effects[f"{r}.{d}"] = round(b, 4)
    t_mean = float(np.mean([picked[r]["similarity"] for r in roles]))
    delta[cat] += float(rng.normal(0.0, RE_SD * (1.0 - t_mean)))
    delta[side] += float(rng.normal(0.0, SIDE_SD * (1.0 - t_mean)))
    coupling = np.zeros(n_proc)
    ref = _catalyst_descriptor(config, pool, sp.get("couples_to"))
    c = float(rng.normal(0.0, C_SD))
    first = roles[0]
    steric_change = float(picked[first]["z_steric"] - originals[first]["z_steric"])
    if ref is not None:
        coupling[cat] = c * steric_change
    layer = {
        "operator": "substrate_analogues",
        "invented": True,
        "dial": float(dial),
        "target_similarity": round(target_similarity(dial), 3),
        "substrates": {
            r: {
                "smiles": str(picked[r]["smiles"]),
                "similarity": round(float(picked[r]["similarity"]), 3),
            }
            for r in roles
        },
        "card": {sp["roles"][r]["card_key"]: str(picked[r]["smiles"]) for r in roles},
        "slopes": effects,
        "delta_ln_k": {p: round(float(delta[i]), 4) for i, p in enumerate(params.processes)},
        "coupling": {"descriptor": ref, "with": f"{first}.steric", "per_unit": round(c, 4)},
    }
    shift = SubstrateShift(delta=delta, coupling_ref=ref, coupling=coupling)
    return replace(params, substrate=shift), layer


def _catalyst_descriptor(config: Any, pool: Any, named: str | None = None) -> str | None:
    """The catalyst descriptor the coupling acts on: the spec's ``couples_to`` when given (D-077),
    else the catalyst component's first descriptor (D-072); None if the world does not use it."""
    if named is not None:
        return named if named in pool.descriptor_names else None
    for name, f in config.factors.items():
        if getattr(f, "catalyst", False) and f.descriptors:
            ref = f"{name}.{f.descriptors[0]}"
            return ref if ref in pool.descriptor_names else None
    return None


# ---- building the library (RDKit; offline) --------------------------------------------------


def _edits(mol: Any, protected: set[int], subs: list[Any]) -> list[Any]:
    """Molecules one edit away: a substituent on an unprotected aromatic C-H, or an unprotected
    substituent branch on an aromatic atom replaced by another substituent or removed."""
    out = []
    for atom in mol.GetAtoms():
        i = atom.GetIdx()
        if i in protected or not atom.GetIsAromatic():
            continue
        if atom.GetSymbol() == "C" and atom.GetTotalNumHs() == 1:
            out += [_attach(mol, i, s) for s in subs]
        for nb in atom.GetNeighbors():
            j = nb.GetIdx()
            if nb.IsInRing() or j in protected:
                continue
            branch = _branch(mol, i, j)
            if branch & protected:
                continue
            # replaced in one step, so an atom that needs a substituent (an N-alkyl) keeps one
            out += [_replace(mol, branch, i, s) for s in [None, *subs]]
    return [m for m in out if m is not None]


def _branch(mol: Any, ring_atom: int, start: int) -> set[int]:
    seen, stack = {start}, [start]
    while stack:
        a = mol.GetAtomWithIdx(stack.pop())
        for nb in a.GetNeighbors():
            k = nb.GetIdx()
            if k != ring_atom and k not in seen:
                seen.add(k)
                stack.append(k)
    return seen


def _replace(mol: Any, branch: set[int], anchor: int, frag: Any) -> Any:
    """``mol`` with ``branch`` removed from ``anchor`` and ``frag`` attached there (None: an H)."""
    from rdkit import Chem

    rw = Chem.RWMol(mol)
    for k in sorted(branch, reverse=True):
        rw.RemoveAtom(k)
    new_anchor = anchor - sum(1 for k in branch if k < anchor)
    a = rw.GetAtomWithIdx(new_anchor)
    a.SetNoImplicit(False)
    a.SetNumExplicitHs(0)
    m = rw.GetMol()
    if frag is not None:
        combo = Chem.RWMol(Chem.CombineMols(m, frag))
        combo.AddBond(new_anchor, m.GetNumAtoms(), Chem.BondType.SINGLE)
        m = combo.GetMol()
    try:
        Chem.SanitizeMol(m)
        return m
    except Exception:  # an edit RDKit cannot sanitise is simply not an analogue
        return None


def _attach(mol: Any, idx: int, frag: Any) -> Any:
    from rdkit import Chem

    combo = Chem.RWMol(Chem.CombineMols(mol, frag))
    combo.AddBond(idx, mol.GetNumAtoms(), Chem.BondType.SINGLE)
    a = combo.GetAtomWithIdx(idx)
    a.SetNumExplicitHs(0)
    try:
        m = combo.GetMol()
        Chem.SanitizeMol(m)
        return m
    except Exception:  # not a valid molecule
        return None


def _descriptors(mol: Any, site: int) -> tuple[float, float]:
    """Gasteiger charge at the reacting atom, and heavy atoms in the substituents of its ring
    neighbours (steric crowding next to the reacting site)."""
    from rdkit.Chem import AllChem

    m = AllChem.AddHs(mol)
    AllChem.ComputeGasteigerCharges(m)
    q = float(m.GetAtomWithIdx(site).GetDoubleProp("_GasteigerCharge"))
    bulk = 0
    for nb in mol.GetAtomWithIdx(site).GetNeighbors():
        if not nb.IsInRing():
            continue
        for sub in nb.GetNeighbors():
            if sub.GetIdx() != site and not sub.IsInRing():
                bulk += len(_branch(mol, nb.GetIdx(), sub.GetIdx()))
    return q, float(bulk)


def build(chemistry: str) -> Path:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    sp = spec(chemistry)
    fpk = sp["fingerprint"]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=fpk["radius"], fpSize=fpk["bits"])
    subs = [Chem.MolFromSmiles(s) for s in sp["substituents"]]
    rows = []
    for role, r in sp["roles"].items():
        orig = Chem.MolFromSmiles(r["original"])
        req = Chem.MolFromSmarts(r["require"])
        forbid = [Chem.MolFromSmarts(f) for f in r.get("forbid", [])]
        site_q = next(a.GetIdx() for a in req.GetAtoms() if a.GetAtomMapNum() == 1)
        match = orig.GetSubstructMatches(req)
        if len(match) != 1:
            raise ValueError(f"{role}: the original must match the reaction SMARTS once")
        keep = [k for k, a in enumerate(req.GetAtoms()) if a.GetAtomMapNum() > 0]
        protected = {match[0][k] for k in keep}  # only the mapped atoms are never edited
        level1 = _edits(orig, protected, subs)
        found = {Chem.MolToSmiles(orig): orig}
        for m in level1:
            found.setdefault(Chem.MolToSmiles(m), m)
        for m in list(found.values()):  # second edit
            mm = m.GetSubstructMatches(req)
            if len(mm) != 1:
                continue
            for m2 in _edits(m, {mm[0][k] for k in keep}, subs):
                found.setdefault(Chem.MolToSmiles(m2), m2)
        fp0 = gen.GetFingerprint(orig)
        limit = orig.GetNumHeavyAtoms() + int(sp["max_extra_heavy_atoms"])
        for smi in sorted(found):
            m = Chem.MolFromSmiles(smi)
            if m is None or m.GetNumHeavyAtoms() > limit:
                continue
            hits = m.GetSubstructMatches(req)
            if len(hits) != 1 or any(m.HasSubstructMatch(f) for f in forbid):
                continue
            q, bulk = _descriptors(m, hits[0][site_q])
            sim = DataStructs.TanimotoSimilarity(fp0, gen.GetFingerprint(m))
            rows.append({"role": role, "smiles": smi, "similarity": round(sim, 4),
                         "electronic": round(q, 5), "steric": bulk})  # fmt: skip
    df = pd.DataFrame(rows)
    for d in DESCRIPTORS:  # standardised over each role's library (median, IQR; Section 4.3)
        for _, g in df.groupby("role"):
            iqr = float(g[d].quantile(0.75) - g[d].quantile(0.25)) or float(g[d].std()) or 1.0
            df.loc[g.index, f"z_{d}"] = ((g[d] - g[d].median()) / iqr).round(4)
    path = library_path(chemistry)
    out = df.sort_values(["role", "similarity"], ascending=[True, False])
    out.to_csv(path, index=False, lineterminator="\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.worlds.substrates")
    parser.add_argument("command", choices=("build",))
    parser.add_argument("chemistry")
    args = parser.parse_args(argv)
    path = build(args.chemistry)
    df = pd.read_csv(path)
    for role, g in df.groupby("role"):
        q = np.quantile(g["similarity"], [0.5, 0.9])
        print(f"{role}: {len(g)} analogues; similarity median {q[0]:.2f}, 90th {q[1]:.2f}; "
              f"in each dial band: " + ", ".join(
                  f"{v:g}:{int(((g['similarity'] - target_similarity(v)).abs() <= BAND).sum())}"
                  for v in (0.05, 0.25, 0.5, 0.75, 1.0)))  # fmt: skip
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
