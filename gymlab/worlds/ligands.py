"""Kraken ligands in a world (D-070): swap a configuration's ligands for kraken phosphines.

The model sees a ligand only through its descriptors (z, standardised with the catalogue-wide
median and IQR, Section 4.3) and its own structured residual. A world with a new ligand set
keeps everything else: the shared parameters, the other factors' residuals, and the residual of
every original ligand it keeps. A new ligand's residual (and its row of any ligand × other-factor
residual) is drawn at the world's own scale τ, seeded by the world seed and the kraken entry, so
the same ligand in the same world behaves the same whatever set it joins. The roughness dial's
per-level terms follow the slot, not the ligand (a limitation, D-070).

Inside or outside: a ligand inside the convex hull of the original ligands' descriptors, in the
model's ligand-descriptor space, is an interpolation. Outside it, the linear free-energy terms
extrapolate, and the explorer says so. Where the descriptors outnumber the original ligands
(version 3), the hull is flat. "Inside" then means the two-gate domain (PI, D-086): within the
original ligands' range on every descriptor, no further from the nearest original ligand than
their typical leave-one-out spacing, and no further off the plane of their leading components than
their typical leave-one-out distance. The extended test set's two ligands are never inside, so no
world offers them as new ligands.
"""

from __future__ import annotations

import csv
import zlib
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from gymlab.config.schema import ChemistryConfig
from gymlab.worlds.design import DesignEncoder, component_levels
from gymlab.worlds.params import WorldParams

LIGAND_CLASS = "phosphine"
DOMAIN_COMPONENTS = 5  # the original ligands' leading components (90% of their variance; D-086)
# The extended test set's ligands (P1.9; docs/data_cards/shields_extended.md): never offered as
# new ligands. Kept equal to validate.extended.NEW_LIGANDS by a test.
TEST_LIGANDS = ("kraken:162", "kraken:5")
MIN_LIGANDS, MAX_LIGANDS = 2, 16
_STREAM_LEVEL, _STREAM_PAIR = 0x1164, 0x1165


@dataclass(frozen=True)
class LigandCatalogue:
    factor: str  # the configuration's ligand factor
    descriptors: tuple[str, ...]  # the model's ligand descriptors
    z: pd.DataFrame  # entry -> standardised descriptors, every kraken phosphine
    raw: pd.DataFrame  # entry -> descriptor values in their own units
    smiles: pd.Series
    original: dict[str, str]  # the configuration's ligand name -> kraken entry
    inside: pd.Series  # entry -> inside the original ligands' region (hull, or D-086's domain)
    distance: pd.Series | None = None  # entry -> distance to the nearest original ligand (v3)

    def name_of(self, entry: str) -> str:
        """The level name a ligand gets: its own name if it is an original ligand, else its
        kraken entry (which reveals nothing about the published reaction)."""
        back = {e: n for n, e in self.original.items()}
        return back.get(entry, entry)


_CACHE: dict[tuple[str, str, float], LigandCatalogue] = {}


def catalogue(config: ChemistryConfig) -> LigandCatalogue:
    """Every kraken phosphine, placed in the configuration's ligand-descriptor space."""
    from gymlab.descriptors import lookup
    from gymlab.descriptors.catalogue import TABLES
    from gymlab.descriptors.scaling import read_scaling

    version = config.catalogue  # the table of the configuration's catalogue version (D-077)
    table_path = lookup.phosphine_path(version)
    key = (config.chemistry, version, table_path.stat().st_mtime)  # FileNotFoundError if absent
    if key in _CACHE:
        return _CACHE[key]
    path = TABLES / f"{config.chemistry.split('_')[0]}_levels_{version}.csv"
    with open(path, encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["class"] == LIGAND_CLASS]
    if not rows:
        raise ValueError(f"{config.chemistry}: no factor maps to the {LIGAND_CLASS} catalogue")
    factor = rows[0]["factor"]
    descs = tuple(config.factors[factor].descriptors or ())
    table = lookup.phosphine_table(version)
    scale = read_scaling(TABLES / f"scaling_{version}.json")[LIGAND_CLASS]
    raw = table[list(descs)].astype(float)
    z = pd.DataFrame({d: (raw[d] - scale[d].median) / scale[d].iqr for d in descs})
    original = {r["level"]: r["entry"] for r in rows}
    ref = z.loc[list(original.values())].to_numpy()
    distance = None
    if ref.shape[1] >= ref.shape[0]:  # version 3: the two-gate domain (D-086)
        dom = domain(z.to_numpy(), ref)
        inside = pd.Series(dom["inside"], index=z.index)
        inside[list(original.values())] = True
        inside[[e for e in TEST_LIGANDS if e in inside.index]] = False
        distance = pd.Series(dom["distance"], index=z.index)
    else:
        inside = pd.Series(inside_hull(z.to_numpy(), ref), index=z.index)
    cat = LigandCatalogue(factor, descs, z, raw, table["smiles"].astype(str), original, inside,
                          distance)  # fmt: skip
    _CACHE.clear()
    _CACHE[key] = cat
    return cat


def domain(points: np.ndarray, reference: np.ndarray,
           components: int = DOMAIN_COMPONENTS) -> dict[str, Any]:  # fmt: skip
    """The two-gate domain of the reference ligands (PI, D-086), in standardised descriptors.

    Gate 1: no descriptor outside the reference ligands' range. Gate 2: the distance to the
    nearest reference ligand, and the distance off the plane of the references' leading
    ``components``, both at most the references' own typical (median) leave-one-out values. The
    limits come from the references alone."""
    n = len(reference)
    k = min(components, n - 2)

    def nearest(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
        return np.asarray(np.sqrt(((x[:, None, :] - ref[None]) ** 2).sum(-1)).min(1))

    def plane(ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu = ref.mean(0)
        _, _, vt = np.linalg.svd(ref - mu, full_matrices=False)
        return mu, vt[:k].T

    def off(x: np.ndarray, mu: np.ndarray, p: np.ndarray) -> np.ndarray:
        c = x - mu
        return np.asarray(((c - (c @ p) @ p.T) ** 2).sum(1))

    loo_d = [nearest(reference[i : i + 1], np.delete(reference, i, 0))[0] for i in range(n)]
    loo_q = [off(reference[i : i + 1], *plane(np.delete(reference, i, 0)))[0] for i in range(n)]
    d_max, q_max = float(np.median(loo_d)), float(np.median(loo_q))
    lo, hi = reference.min(0), reference.max(0)
    outside = ((points < lo) | (points > hi)).sum(1)
    distance = nearest(points, reference)
    off_plane = off(points, *plane(reference))
    inside = (outside == 0) & (distance <= d_max) & (off_plane <= q_max)
    return {"inside": inside, "outside": outside, "distance": distance, "off_plane": off_plane,
            "distance_max": d_max, "off_plane_max": q_max}  # fmt: skip


def inside_hull(points: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Whether each point lies in the region the reference ligands cover.

    With more reference points than dimensions: the convex hull of ``reference`` (an interval in
    one dimension). With as many dimensions as points or more (version 3: 20 descriptors, 12
    ligands), the hull is flat and no other ligand can lie in it, so a point counts as inside when
    every descriptor lies within the reference ligands' range (D-077)."""
    n, d = reference.shape
    if d == 1 or d >= n:
        lo, hi = reference.min(axis=0), reference.max(axis=0)
        return np.asarray(((points >= lo) & (points <= hi)).all(axis=1))
    from scipy.spatial import Delaunay

    return np.asarray(Delaunay(reference).find_simplex(points) >= 0)


def check_entries(cat: LigandCatalogue, entries: list[str]) -> list[str]:
    """A ligand set the explorer accepts: known kraken entries, no repeats, 2 to 16."""
    entries = [e.strip() for e in entries if e.strip()]
    if not MIN_LIGANDS <= len(entries) <= MAX_LIGANDS:
        raise ValueError(f"choose {MIN_LIGANDS} to {MAX_LIGANDS} ligands, got {len(entries)}")
    if len(set(entries)) != len(entries):
        raise ValueError("a ligand appears twice")
    unknown = [e for e in entries if e not in cat.z.index]
    if unknown:
        raise ValueError(f"not kraken entries: {unknown[:5]}")
    return entries


def _entry_number(entry: str) -> int:
    tail = entry.rsplit(":", 1)[-1]
    return int(tail) if tail.isdigit() else zlib.crc32(entry.encode())


def _new_effect(template: np.ndarray, tau: float, rng: np.random.Generator,
                size: tuple[int, ...]) -> np.ndarray:  # fmt: skip
    """A fresh residual shaped like ``template``'s rows: one draw per row, copied into every
    process the template's residual acts on (turnover, and the side reaction if it shares it)."""
    targets = np.flatnonzero(np.any(template.reshape(-1, template.shape[-1]) != 0, axis=0))
    out = np.zeros((*size, template.shape[-1]))
    draw = rng.normal(0.0, tau, size=size)
    for j in targets:
        out[..., j] = draw
    return out


def _tau(params: WorldParams, key: str, eff: np.ndarray) -> float:
    """The world's own residual scale; estimated from its effects if it was not recorded."""
    if key in params.residual_tau:
        return float(params.residual_tau[key])
    v = eff[np.nonzero(eff)]
    return float(np.std(v, ddof=1)) if v.size > 1 else 0.0


def swap_residuals(params: WorldParams, factor: str, old: list[str], names: list[str],
                   entries: list[str], seed: int, z_old: pd.DataFrame | None = None,
                   z_new: pd.DataFrame | None = None) -> WorldParams:  # fmt: skip
    """Residuals for a new ligand list: kept ligands keep theirs, new ones draw their own."""

    def rng(stream: int, entry: str) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([seed, stream, _entry_number(entry)]))

    level = dict(params.level_effects)
    nu = params.residual_nu.get(factor)
    gp = params.residual_gp.get(factor)
    if factor in level and gp is not None and z_old is not None and z_new is not None:
        eff = level[factor]
        tau = _tau(params, factor, eff)
        from gymlab.worlds.sampler import gp_kernel

        eta, ell = gp
        xo = z_old.loc[old].to_numpy(dtype=float)
        f_old = params.residual_gp_f[factor]
        kinv = np.linalg.inv(gp_kernel(xo, xo, eta, ell) + 1e-6 * np.eye(len(xo)))
        rows = []
        for n, e in zip(names, entries, strict=True):
            if n in old:
                rows.append(eff[old.index(n)])
                continue
            x = z_new.loc[[e]].to_numpy(dtype=float)
            kx = gp_kernel(x, xo, eta, ell)[0]
            mean = float(kx @ kinv @ f_old)  # inherited from similar ligands (change 6a)
            var = max(eta**2 - float(kx @ kinv @ kx), 0.0)
            r = rng(_STREAM_LEVEL, e)
            own = tau * (r.standard_t(nu) if nu else r.normal())
            row = np.zeros(eff.shape[1])
            targets = np.flatnonzero(np.any(eff != 0, axis=0))
            row[targets] = mean + np.sqrt(var) * r.normal() + own
            rows.append(row)
        level[factor] = np.stack(rows)
    elif factor in level:
        eff, tau = level[factor], _tau(params, factor, level[factor])
        rows = [
            eff[old.index(n)] if n in old else _new_effect(eff, tau, rng(_STREAM_LEVEL, e), ())
            for n, e in zip(names, entries, strict=True)
        ]
        level[factor] = np.stack(rows)
    pair = dict(params.pair_effects)
    for (a, b), eff in params.pair_effects.items():
        if factor not in (a, b):
            continue
        tau = _tau(params, f"{a}×{b}", eff)
        m = eff if a == factor else np.swapaxes(eff, 0, 1)  # ligand first
        rows = [
            m[old.index(n)]
            if n in old
            else _new_effect(m, tau, rng(_STREAM_PAIR, e), (m.shape[1],))
            for n, e in zip(names, entries, strict=True)
        ]
        new = np.stack(rows)
        pair[(a, b)] = new if a == factor else np.swapaxes(new, 0, 1)
    return replace(params, level_effects=level, pair_effects=pair)


def ligand_world(config: ChemistryConfig, encoder: DesignEncoder, params: WorldParams,
                 entries: list[str], seed: int) -> tuple[ChemistryConfig, DesignEncoder,
                                                          WorldParams]:  # fmt: skip
    """The configuration, encoder and parameters of ``params``'s world with its ligands
    replaced by ``entries`` (kraken entries, in order)."""
    cat = catalogue(config)
    entries = check_entries(cat, entries)
    f = cat.factor
    old = component_levels(config)[f]
    names = [cat.name_of(e) for e in entries]
    factors = dict(config.factors)
    factors[f] = factors[f].model_copy(update={"levels": names})
    cfg = config.model_copy(update={"factors": factors})
    z_tables = dict(encoder.z_tables)
    z_tables[f] = cat.z.loc[entries, list(cat.descriptors)].set_axis(names)
    enc = DesignEncoder(cfg, z_tables, c_ref=encoder.c_ref, t_ref=encoder.t_ref)
    return cfg, enc, swap_residuals(params, f, old, names, entries, seed,
                                    encoder.z_tables[f], cat.z)  # fmt: skip


def ligand_map(cat: LigandCatalogue) -> dict[str, Any]:
    """The explorer's 2-D map of kraken (D-077). With two descriptors, the descriptors themselves,
    where the outline of the original ligands is the region "inside" uses (``region: hull``).
    With more, the first two principal components of the standardised descriptors over every
    kraken phosphine, each signed so its largest loading is positive; no outline is drawn, as
    "inside" is then the range on every descriptor (``region: range``)."""
    z = cat.z.to_numpy(dtype=float)
    n_ref = len(cat.original)
    if z.shape[1] <= 2:  # one descriptor: no map; the page says so
        xy, labels = z.T, list(cat.descriptors)
    else:
        centred = z - z.mean(axis=0)
        _, s, vt = np.linalg.svd(centred, full_matrices=False)
        top = np.argmax(np.abs(vt[:2]), axis=1)  # each component's largest loading
        axes = vt[:2] * np.sign(vt[[0, 1], top])[:, None]
        xy = (centred @ axes.T).T
        share = s[:2] ** 2 / float(np.sum(s**2))
        labels = [f"PC{k + 1} ({100 * share[k]:.0f}% of the variance)" for k in range(2)]
    region = "hull" if 1 < z.shape[1] < n_ref else "range"
    return {"labels": labels, "region": region,
            "xy": [[round(float(v), 4) for v in row] for row in xy]}  # fmt: skip


def outside_count(cat: LigandCatalogue) -> list[int]:
    """For each kraken phosphine, how many descriptors lie outside the original ligands' range."""
    ref = cat.z.loc[list(cat.original.values())]
    out = (cat.z < ref.min()) | (cat.z > ref.max())
    return [int(n) for n in out.sum(axis=1)]


def catalogue_json(cat: LigandCatalogue) -> dict[str, Any]:
    """The explorer's ligand picker: every kraken phosphine, columnar to keep it small."""
    return {
        "factor": cat.factor,
        "descriptors": list(cat.descriptors),
        "original": [{"name": n, "entry": e} for n, e in cat.original.items()],
        "entry": cat.z.index.tolist(),
        "smiles": cat.smiles.reindex(cat.z.index).tolist(),
        "z": [[round(float(x), 4) for x in cat.z[d]] for d in cat.descriptors],
        "raw": [[round(float(x), 5) for x in cat.raw[d]] for d in cat.descriptors],
        "inside": [bool(x) for x in cat.inside],
        "n_inside": int(cat.inside.sum()),
        "distance": None if cat.distance is None else [round(float(x), 3) for x in cat.distance],
        "n_outside_descriptors": outside_count(cat),
        "map": ligand_map(cat),
    }
