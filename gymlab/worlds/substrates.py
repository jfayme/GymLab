"""Substrate analogues: the substrate dial, an invented layer (D-072).

    uv run python -m gymlab.worlds.substrates build shields_direct_arylation   # needs RDKit

The calibration data have one substrate pair, so the model has learnt nothing about substrates.
The dial replaces them with real analogues, less similar to the originals as it rises, so that a
language-model agent cannot recognise the published reaction (plan, R4). What the analogues do
to the rates is invented, drawn from priors, and recorded in the world's layer:

- each role (aryl bromide, heteroarene, ...) has two descriptors at its reacting atom,
  standardised over the analogue library (median and IQR; D-088):
  - electronic: the sum of the Hammett constants of the reacting ring's substituents by
    position (meta: σm; ortho and para: σp), from the spec's table;
  - steric: the percent buried volume (3.5 Å sphere) at a virtual Pd 2.0 Å from the reacting
    atom along its bond to the leaving atom, Boltzmann-averaged over an MLIP conformer ensemble
    (``gymlab.descriptors.conformer``, the kraken-style pipeline of D-028);
- turnover shifts by Σ b·Δd over the roles' descriptors, b drawn from the spec's prior for that
  role and descriptor (signs from chemistry, D-088; Normal(0, B_SD) where the spec gives none),
  plus a residual that grows with dissimilarity, Normal(0, RE_SD·(1 − T̄)); the side reaction
  gets its own, smaller residual, so selectivity changes too;
- the first role's steric change couples to a catalyst descriptor, the spec's ``couples_to``
  (ligand bulk for Shields; D-077) or else the catalyst component's first descriptor, with c
  drawn from the spec's ``coupling`` prior (Normal(0, C_SD) where it gives none), so the best
  ligand can move with the substrate.

Analogues come from up to two edits of each original: a substituent added to an aromatic C-H,
or a substituent branch replaced or removed, never touching the SMARTS atoms with a map number.
The reaction SMARTS must then match exactly once and no forbidden pattern may occur. Of those,
the spec's ``library_size`` per role are kept: spread over the dial's similarity range, the
most varied in the cheap descriptors within each band (D-088). Only the kept ones get the MLIP
conformer search. The library is generated offline and committed (it is GymLab's own
enumeration); the website reads it without RDKit.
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
PD_C_DISTANCE = 2.0  # Å, a typical Pd–C(aryl) bond: the virtual metal's place (D-088)
STERIC_CACHE = ROOT / "data" / "processed" / "substrates"  # MLIP results, one file per chemistry
# The Shields data hold one substrate pair, so nothing about substrates is fitted: every
# substrate effect is an arbitrary prior draw, recorded with each world (PI, D-089).
BASIS = (
    "invented: the Shields data hold one substrate pair, so no substrate effect comes from "
    "experimental data; the slopes are draws from hand-set priors (D-088, D-089)"
)
SLOW_MLIP_SECONDS = 60  # a molecule taking longer is flagged in the build log (D-088)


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


def _apply_picked(
    params: Any,
    pool: Any,
    sp: dict[str, Any],
    roles: list[str],
    originals: dict[str, pd.Series],
    picked: dict[str, pd.Series],
    rng: np.random.Generator,
    config: Any,
    meta: dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Apply substrate rate shifts and steric coupling for already-picked role rows."""
    from dataclasses import replace

    from gymlab.worlds.params import SubstrateShift

    n_proc = len(params.processes)
    cat, side = params.process_index("cat"), params.process_index("side")
    delta = np.zeros(n_proc)
    effects: dict[str, float] = {}
    priors = sp.get("effects", {})
    for r in roles:
        for d in DESCRIPTORS:
            mean, sd = _prior(priors.get(f"{r}.{d}"), B_SD)
            b = float(rng.normal(mean, sd))
            change = float(picked[r][f"z_{d}"] - originals[r][f"z_{d}"])
            delta[cat] += b * change
            effects[f"{r}.{d}"] = round(b, 4)
    t_mean = float(np.mean([picked[r]["similarity"] for r in roles]))
    delta[cat] += float(rng.normal(0.0, RE_SD * (1.0 - t_mean)))
    delta[side] += float(rng.normal(0.0, SIDE_SD * (1.0 - t_mean)))
    coupling = np.zeros(n_proc)
    ref = _catalyst_descriptor(config, pool, sp.get("couples_to"))
    c_mean, c_sd = _prior(sp.get("coupling"), C_SD)
    c = float(rng.normal(c_mean, c_sd))
    first = roles[0]
    steric_change = float(picked[first]["z_steric"] - originals[first]["z_steric"])
    if ref is not None:
        coupling[cat] = c * steric_change
    swapped = {r for r in roles if float(picked[r]["similarity"]) < 1.0}
    layer: dict[str, Any] = {
        "operator": "substrate_analogues",
        "invented": True,
        "basis": BASIS,
        **meta,
        "substrates": {
            r: {
                "smiles": str(picked[r]["smiles"]),
                "similarity": round(float(picked[r]["similarity"]), 3),
            }
            for r in roles
        },
        "card": {
            sp["roles"][r]["card_key"]: str(picked[r]["smiles"]) for r in roles if r in swapped
        },
        "slopes": effects,
        "delta_ln_k": {p: round(float(delta[i]), 4) for i, p in enumerate(params.processes)},
        "coupling": {"descriptor": ref, "with": f"{first}.steric", "per_unit": round(c, 4)},
    }
    shift = SubstrateShift(delta=delta, coupling_ref=ref, coupling=coupling)
    return replace(params, substrate=shift), layer


def apply_substrate(params: Any, pool: Any, dial: float, seed: int,
                    config: Any) -> tuple[Any, dict[str, Any]]:  # fmt: skip
    """The world with analogue substrates: shifted rate constants and the layer record."""
    chem = config.chemistry
    sp, lib = spec(chem), library(chem)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5B5]))
    roles = list(sp["roles"])
    picked = {r: choose(lib, r, dial, rng) for r in roles}
    originals = {r: lib[(lib["role"] == r) & (lib["similarity"] >= 1.0)].iloc[0] for r in roles}
    meta = {
        "dial": float(dial),
        "target_similarity": round(target_similarity(dial), 3),
    }
    return _apply_picked(params, pool, sp, roles, originals, picked, rng, config, meta)


def parse_substrate_selection(chemistry: str, raw: dict[str, str]) -> dict[str, str | float]:
    """Validate per-role substrate selections: each value is either an exact library SMILES for
    that role or a distance dial in [0, 1] (rounded to 0.05). Original Shields SMILES and 0.0
    are omitted (no swap for that role)."""
    sp, lib = spec(chemistry), library(chemistry)
    roles = list(sp["roles"])
    unknown = set(raw) - set(roles)
    if unknown:
        raise ValueError(f"unknown substrate role(s) {sorted(unknown)}; expected {roles}")
    out: dict[str, str | float] = {}
    for role, text in raw.items():
        val = text.strip()
        if not val:
            continue
        rows = lib[lib["role"] == role]
        hit = rows[rows["smiles"] == val]
        if len(hit) == 1:
            if float(hit.iloc[0]["similarity"]) < 1.0:
                out[role] = val
            continue
        try:
            dist = float(val)
        except ValueError as e:
            raise ValueError(
                f"unknown {role} substrate {val!r}; pass a library SMILES or a distance in [0, 1]"
            ) from e
        if not np.isfinite(dist) or not 0.0 <= dist <= 1.0:
            raise ValueError(f"{role} distance must be in [0, 1], got {val!r}")
        rounded = round(round(dist / 0.05) * 0.05, 2)
        if rounded > 0.0:
            out[role] = rounded
    return out


def apply_substrate_roles(
    params: Any,
    pool: Any,
    selection: dict[str, str | float],
    seed: int,
    config: Any,
    *,
    guard_top: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Apply independent per-family substrate swaps (exact library SMILES or per-role distance
    dials in (0, 1]). Unspecified roles keep their original Shields substrate."""
    if not selection:
        return params, {}
    chem = config.chemistry
    sp, lib = spec(chem), library(chem)
    roles = list(sp["roles"])
    unknown = set(selection) - set(roles)
    if unknown:
        raise ValueError(f"unknown substrate role(s) {sorted(unknown)}; expected {roles}")
    originals = {r: lib[(lib["role"] == r) & (lib["similarity"] >= 1.0)].iloc[0] for r in roles}
    picked: dict[str, pd.Series] = {}
    role_dials: dict[str, float] = {}
    for idx, r in enumerate(roles):
        if r not in selection:
            picked[r] = originals[r]
            role_dials[r] = 0.0
            continue
        choice = selection[r]
        if isinstance(choice, str):
            rows = lib[(lib["role"] == r) & (lib["smiles"] == choice)]
            if len(rows) != 1:
                raise ValueError(f"unknown {r} substrate {choice!r}")
            picked[r] = rows.iloc[0]
            sim = float(picked[r]["similarity"])
            role_dials[r] = (
                0.0
                if sim >= 1.0
                else round(float(np.clip((T_CLOSE - sim) / (T_CLOSE - T_FAR), 0.05, 1.0)), 2)
            )
        else:
            d = float(choice)
            if not 0.0 <= d <= 1.0:
                raise ValueError(f"{r} distance must be in [0, 1], got {d}")
            role_dials[r] = round(d, 2)
            if d == 0.0:
                picked[r] = originals[r]
            else:
                role_rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5B5, idx + 1]))
                picked[r] = choose(lib, r, d, role_rng)
    if all(float(picked[r]["similarity"]) >= 1.0 for r in roles):
        return params, {}
    # Consistent per-seed slope/coupling stream so swapping one substrate probes the same chemistry
    eff_rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5B5, 0]))
    mean_sim = float(np.mean([float(picked[r]["similarity"]) for r in roles]))
    meta = {
        "dial": round(float(np.mean(list(role_dials.values()))), 3),
        "role_dials": role_dials,
        "target_similarity": round(mean_sim, 3),
    }
    out, layer = _apply_picked(params, pool, sp, roles, originals, picked, eff_rng, config, meta)
    if guard_top:
        from gymlab.worlds.dials import keep_top

        out, layer["shift_ln_k_cat"] = keep_top(params, out, pool)
    return out, layer


def _prior(entry: dict[str, Any] | None, sd: float) -> tuple[float, float]:
    """(mean, sd) of an invented slope: the spec's prior (D-088), else sign-free (D-072)."""
    if not entry:
        return 0.0, sd
    return float(entry["mean"]), float(entry["sd"])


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


POSITIONS = {1: "ortho", 2: "meta", 3: "para"}


def _reacting_ring(mol: Any, site: int) -> list[int]:
    rings = [list(r) for r in mol.GetRingInfo().AtomRings() if site in r]
    if not rings:
        raise ValueError("the reacting atom is not in a ring")
    return min(rings, key=len)


def ring_substituents(mol: Any, site: int) -> list[tuple[str, str]]:
    """(position relative to the reacting atom, fragment SMILES with * at the ring atom) of every
    substituent on the reacting ring, the reacting atom's own excluded. Ring substituents
    (cyclopropyl) count like any other (D-088)."""
    from rdkit import Chem

    ring = _reacting_ring(mol, site)
    dist = Chem.GetDistanceMatrix(mol)
    element_symbols = [x.GetSymbol() for x in mol.GetAtoms()]
    out = []
    for a in ring:
        if a == site:
            continue
        for nb in mol.GetAtomWithIdx(a).GetNeighbors():
            if nb.GetIdx() in ring:
                continue
            branch = _branch(mol, a, nb.GetIdx())
            symbols = element_symbols.copy()
            symbols[a] = "*"  # the ring atom becomes the fragment's attachment point
            frag = Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(branch | {a}),
                                            atomSymbols=symbols)  # fmt: skip
            out.append((POSITIONS[int(dist[site][a])], Chem.CanonSmiles(frag)))
    return out


def hammett_table(sp: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """The spec's Hammett constants, keyed by canonical fragment SMILES: (σm, σp)."""
    from rdkit import Chem

    return {Chem.CanonSmiles(k): (float(v[0]), float(v[1])) for k, v in sp["hammett"].items()}


def hammett_sum(mol: Any, site: int, table: dict[str, tuple[float, float]]) -> float:
    """Σσ over the reacting ring's substituents: σm at meta, σp at para and at ortho (the ortho
    steric part is the steric descriptor's; D-088). An unknown fragment is an error."""
    total = 0.0
    for position, frag in ring_substituents(mol, site):
        if frag not in table:
            raise KeyError(f"no Hammett constants for {frag}")
        sigma_m, sigma_p = table[frag]
        total += sigma_m if position == "meta" else sigma_p
    return total


def ortho_bulk(mol: Any, site: int) -> float:
    """Heavy atoms of the substituents next to the reacting atom, ring substituents included:
    the cheap steric measure used to choose the library (D-088 fixed the old count, which left
    out substituents that are rings, such as cyclopropyl)."""
    ring = set(_reacting_ring(mol, site))
    bulk = 0
    for nb in mol.GetAtomWithIdx(site).GetNeighbors():
        if nb.GetIdx() not in ring:
            continue
        for sub in nb.GetNeighbors():
            if sub.GetIdx() != site and sub.GetIdx() not in ring:
                bulk += len(_branch(mol, nb.GetIdx(), sub.GetIdx()))
    return float(bulk)


def virtual_metal_sterics(ensemble: Any, site: int, leaving: int,
                          temperature: float = 298.15) -> dict[str, float]:  # fmt: skip
    """Percent buried volume (morfeus, 3.5 Å sphere, H excluded) at a virtual Pd placed
    PD_C_DISTANCE from the reacting atom along its bond to the leaving atom, which is excluded;
    the Boltzmann average over the ensemble (MLIP energies) and the minimum (D-088)."""
    import morfeus

    numbers = [int(z) for z in ensemble.numbers]
    metal = len(numbers) + 1  # morfeus counts from 1
    values = []
    for xyz in np.asarray(ensemble.coords, dtype=float):
        bond = xyz[leaving] - xyz[site]
        pd_xyz = xyz[site] + PD_C_DISTANCE * bond / np.linalg.norm(bond)
        bv = morfeus.BuriedVolume([*numbers, 46], np.vstack([xyz, pd_xyz]), metal,
                                  excluded_atoms=[metal, leaving + 1],
                                  z_axis_atoms=[site + 1])  # fmt: skip
        values.append(100.0 * float(bv.fraction_buried_volume))
    w = ensemble.boltzmann_weights(temperature)
    return {"steric": float(np.sum(w * np.asarray(values))), "steric_min": float(min(values)),
            "n_conformers": float(len(values))}  # fmt: skip


def _sites(smiles: str, require: Any, site_q: int, leaving_q: int | None) -> tuple[int, int]:
    """The reacting atom and the leaving atom (the mapped atom 2, or the reacting atom's H) in
    the molecule with explicit hydrogens, whose heavy atoms keep their order."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    hit = mol.GetSubstructMatches(require)[0]
    mol_h = Chem.AddHs(mol)
    site = hit[site_q]
    if leaving_q is not None:
        return site, hit[leaving_q]
    h = [n.GetIdx() for n in mol_h.GetAtomWithIdx(site).GetNeighbors() if n.GetAtomicNum() == 1]
    return site, h[0]


def select_analogues(rows: pd.DataFrame, n: int) -> pd.DataFrame:
    """``n`` analogues spread over the dial's similarity range (bins of width BAND from
    T_FAR − BAND to T_CLOSE + BAND, filled as evenly as their candidates allow), the most varied
    within each bin: greedy maximin on the standardised electronic and ortho-bulk values,
    starting from the most extreme. Deterministic (D-088)."""
    lo, hi = T_FAR - BAND, T_CLOSE + BAND
    cand = rows[(rows["similarity"] >= lo) & (rows["similarity"] <= hi)]
    cand = cand.sort_values("smiles").reset_index(drop=True)
    if len(cand) <= n:
        return cand
    x = cand[["electronic", "bulk"]].to_numpy(dtype=float)
    iqr = np.subtract(*np.percentile(x, [75, 25], axis=0))
    x = (x - np.median(x, axis=0)) / np.where(iqr > 0, iqr, 1.0)
    edges = np.linspace(lo, hi, round((hi - lo) / BAND) + 1)
    bins = np.clip(np.digitize(cand["similarity"], edges[1:-1]), 0, len(edges) - 2)
    counts = np.bincount(bins, minlength=len(edges) - 1)
    quota = np.zeros_like(counts)
    while quota.sum() < n:  # fill evenly; a bin with too few candidates gives its share away
        open_bins = np.flatnonzero(quota < counts)
        share = max(1, (n - int(quota.sum())) // len(open_bins))
        for ob in open_bins:
            quota[ob] += min(share, counts[ob] - quota[ob], n - int(quota.sum()))
    keep: list[int] = []
    for b in range(len(counts)):
        idx = [int(i) for i in np.flatnonzero(bins == b)]
        chosen: list[int] = []

        def spread(i: int, chosen: list[int] = chosen) -> float:
            return min(float(np.linalg.norm(x[i] - x[j])) for j in chosen)

        while len(chosen) < quota[b]:
            if not chosen:
                pick = max(idx, key=lambda i: float(np.linalg.norm(x[i])))
            else:
                pick = max((i for i in idx if i not in chosen), key=spread)
            chosen.append(pick)
        keep += chosen
    return cand.iloc[sorted(keep)]


def _steric_cache(chemistry: str) -> Path:
    return STERIC_CACHE / f"{chemistry}_sterics.json"


def mlip_sterics(chemistry: str, smiles: list[str], sites: dict[str, tuple[int, int]],
                 generator: Any = None) -> dict[str, dict[str, float]]:  # fmt: skip
    """Virtual-metal sterics of each molecule from its MLIP conformer ensemble, kept in a cache
    file as each finishes, so an interrupted build resumes (D-088)."""
    import json
    import time

    from rdkit import Chem

    from gymlab.descriptors.conformer import ConformerGenerator

    path = _steric_cache(chemistry)
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(path.read_text("utf-8")) if path.exists() else {}
    gen = generator or ConformerGenerator()
    for k, smi in enumerate(smiles, 1):
        if smi in cache and cache[smi].get("model") == gen.model_name:
            continue
        start = time.perf_counter()
        ens = gen(smi)
        expected = [a.GetAtomicNum() for a in Chem.AddHs(Chem.MolFromSmiles(smi)).GetAtoms()]
        if [int(z) for z in ens.numbers] != expected:
            raise ValueError(f"{smi}: the ensemble's atom order differs from the molecule's")
        site, leaving = sites[smi]
        rec: dict[str, Any] = dict(virtual_metal_sterics(ens, site, leaving))
        rec.update(seconds=round(time.perf_counter() - start, 2), model=str(gen.model_name))
        cache[smi] = rec
        path.write_text(json.dumps(cache, indent=1, sort_keys=True), encoding="utf-8")
        flag = "  (slow)" if rec["seconds"] > SLOW_MLIP_SECONDS else ""
        print(f"[{k}/{len(smiles)}] {smi}: %Vbur {rec['steric']:.1f}, "
              f"{int(rec['n_conformers'])} conformers, {rec['seconds']:.1f} s{flag}",
              flush=True)  # fmt: skip
    return {s: cache[s] for s in smiles}


def build(chemistry: str, generator: Any = None) -> Path:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    sp = spec(chemistry)
    fpk = sp["fingerprint"]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=fpk["radius"], fpSize=fpk["bits"])
    subs = [Chem.MolFromSmiles(s) for s in sp["substituents"]]
    table = hammett_table(sp)
    rows = []
    sites: dict[str, tuple[int, int]] = {}
    for role, r in sp["roles"].items():
        orig = Chem.MolFromSmiles(r["original"])
        req = Chem.MolFromSmarts(r["require"])
        forbid = [Chem.MolFromSmarts(f) for f in r.get("forbid", [])]
        site_q = next(a.GetIdx() for a in req.GetAtoms() if a.GetAtomMapNum() == 1)
        leaving_q = next((a.GetIdx() for a in req.GetAtoms() if a.GetAtomMapNum() == 2), None)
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
        role_rows = []
        for smi in sorted(found):
            m = Chem.MolFromSmiles(smi)
            if m is None or m.GetNumHeavyAtoms() > limit:
                continue
            hits = m.GetSubstructMatches(req)
            if len(hits) != 1 or any(m.HasSubstructMatch(f) for f in forbid):
                continue
            site = hits[0][site_q]
            sim = DataStructs.TanimotoSimilarity(fp0, gen.GetFingerprint(m))
            role_rows.append({"role": role, "smiles": smi, "similarity": round(sim, 4),
                              "electronic": round(hammett_sum(m, site, table), 4),
                              "bulk": ortho_bulk(m, site)})  # fmt: skip
        cands = pd.DataFrame(role_rows)
        original = cands[cands["similarity"] >= 1.0]
        kept = select_analogues(cands[cands["similarity"] < 1.0], int(sp["library_size"]))
        print(f"{role}: {len(cands) - 1} candidates, {len(kept)} kept", flush=True)
        for smi in [*original["smiles"], *kept["smiles"]]:
            sites[smi] = _sites(smi, req, site_q, leaving_q)
        rows += [original, kept]
    df = pd.concat(rows, ignore_index=True)
    sterics = mlip_sterics(chemistry, list(df["smiles"]), sites, generator)
    for key in ("steric", "steric_min", "n_conformers", "seconds"):
        df[key] = [round(float(sterics[s][key]), 3) for s in df["smiles"]]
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
        print(f"{role}: {len(g)} molecules; similarity median {q[0]:.2f}, 90th {q[1]:.2f}; "
              f"MLIP {g['seconds'].sum():.0f} s in all, at most {g['seconds'].max():.0f} s; "
              f"in each dial band: " + ", ".join(
                  f"{v:g}:{int(((g['similarity'] - target_similarity(v)).abs() <= BAND).sum())}"
                  for v in (0.05, 0.25, 0.5, 0.75, 1.0)))  # fmt: skip
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
