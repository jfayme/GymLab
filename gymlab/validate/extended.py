"""The extended EDBO test, run once at the end of Phase 1 (EXECUTION_PLAN.md, Section 7; P1.9).

    uv run python -m gymlab.validate.extended --version 1

The 256 runs of the two new ligands (test tier) are predicted from descriptors only by the
reference fit (all 1,728 grid points, P1.8). Their random effects, per ligand and per ligand ×
base pair, are drawn from the prior, Normal(0, τ), at each posterior draw (the model is
non-centred, so the standard-normal parts are drawn and τ comes from the posterior). The new
ligands are kraken:162 (P(Ph)₂Cy) and kraken:5 (Cy-JohnPhos) (docs/data_cards/shields_extended.md).

Reported: M1 (Spearman, also on non-zero points), M3 (measured percentile, within the 256
runs, of the predicted best) and M6 (dead-zone AUC), with no pass level. This measures how far
ligand extrapolation can be trusted (Section 8.4). The test refuses to run twice: the first
result is final and logged.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

from gymlab.validate.protocol import DESIGN, ROOT, _context
from gymlab.validate.sensitivity import REF_OUT

OUT = ROOT / "data" / "processed" / "extended_test"
NEW_LIGANDS = {"PPh2Cy": "kraken:162", "Cy-JohnPhos": "kraken:5"}
SEED = 20261127


def extended_context() -> dict[str, Any]:
    from gymlab.descriptors.catalogue import TABLES
    from gymlab.descriptors.lookup import level_descriptors
    from gymlab.worlds.design import DesignEncoder

    c = _context()
    cfg = c["cfg"]
    lig = cfg.factors["ligand"]
    levels = [*lig.levels, *NEW_LIGANDS]
    factors = dict(cfg.factors)
    factors["ligand"] = lig.model_copy(update={"levels": levels})
    cfg_x = cfg.model_copy(update={"factors": factors})
    src = TABLES / f"shields_levels_{cfg.catalogue}.csv"
    with open(src, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    rows += [{"factor": "ligand", "level": k, "class": "phosphine", "entry": v}
             for k, v in NEW_LIGANDS.items()]  # fmt: skip
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8",
                                     newline="") as tmp:  # fmt: skip
        w = csv.DictWriter(tmp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tables = level_descriptors(cfg_x, levels_file=Path(tmp.name))
    Path(tmp.name).unlink()
    c.update({"cfg_x": cfg_x, "enc_x": DesignEncoder(cfg_x, tables)})
    return c


def extend_new_levels(draws: dict[str, np.ndarray], factor: str, n_new: int,
                      rng: np.random.Generator, nu: float | None = None) -> dict[str, np.ndarray]:
    """Posterior draws for the model with ``n_new`` levels of ``factor`` appended (D-077).

    The model is non-centred, so each new level's standardised parts are drawn from their
    prior: its own correction (Student-t with ``nu`` where version 3 makes it heavy-tailed,
    else standard normal), its rows of any pair effect, and its GP latent. The GP correction is
    the Cholesky factor of the kernel over all levels times the latent vector; with the new
    levels last, the factor's leading block is the old levels' own factor, so the old values
    stay as fitted and the new ones are draws from the GP conditioned on them. The stored GP
    values are dropped, to be recomputed over every level."""
    s = len(next(iter(draws.values())))
    out = dict(draws)
    for k in list(out):
        if k == f"re_{factor}":
            new = (rng.standard_t(nu, size=(s, n_new)) if nu else rng.normal(size=(s, n_new)))
            out[k] = np.concatenate([out[k], new], axis=1)
        elif k.startswith(f"re_{factor}_"):
            extra = rng.normal(size=(s, n_new, *out[k].shape[2:]))
            out[k] = np.concatenate([out[k], extra], axis=1)
        elif k == f"gp_raw_{factor}":
            out[k] = np.concatenate([out[k], rng.normal(size=(s, n_new))], axis=1)
    out.pop(f"gp_{factor}", None)
    return out


def run(version: int) -> dict[str, Any]:
    from gymlab.validate.protocol import CONFIG as SHIELDS
    from gymlab.validate.protocol import check_version

    check_version(SHIELDS, version)  # records and configuration must agree (D-052)
    import arviz as az
    import pymc as pm

    from gymlab.calibrate.model import build_model, model_spec
    from gymlab.data.shields import load_extended
    from gymlab.validate.metrics import reported_quantiles

    path = OUT / f"v{version}.json"
    if path.exists():
        raise RuntimeError(f"{path} exists: the extended test runs once (P1.9)")
    c = extended_context()
    meta = json.loads((REF_OUT / f"v{version}.json").read_text(encoding="utf-8"))
    from gymlab.validate.sensitivity import structure_of

    structure = structure_of({"selection": {"changes": meta["changes"]}})  # with gates (D-073)
    spec = model_spec(c["cfg_x"], c["enc_x"], c["priors"]).with_structure(**structure)
    post = np.load(REF_OUT / f"v{version}_posterior.npz")
    rng = np.random.default_rng(SEED)
    draws = extend_new_levels({k: post[k] for k in post.files}, "ligand", len(NEW_LIGANDS), rng,
                              dict(spec.heavy_tail).get("ligand"))  # fmt: skip
    ext = load_extended()
    e_x = c["enc_x"].encode(ext[DESIGN])
    grid_x = c["enc_x"].encode(c["grid"][DESIGN])
    thinned = az.from_dict(posterior={k: v[None] for k, v in draws.items()})
    with build_model(spec, c["priors"], grid_x, y=c["grid"]["yield"].to_numpy(float), pool=e_x):
        pp = pm.sample_posterior_predictive(
            thinned,
            var_names=["mu_pool"],
            progressbar=False,
            compile_kwargs={"mode": "JAX"},
            random_seed=SEED,
        )
    mu = np.asarray(pp.posterior_predictive["mu_pool"].values[0])
    from gymlab.calibrate.noise import names as noise_names
    from gymlab.calibrate.noise import sd as noise_sd

    first, second = noise_names(spec.noise_form)
    sa, sr = draws[first][:, None], draws[second][:, None]
    meas = mu + rng.normal(size=mu.shape) * noise_sd(mu, sa, sr, spec.noise_form, spec.y_high)
    _, _, p_zero = reported_quantiles(meas, spec.lod)
    y = ext["yield"].to_numpy(dtype=float)
    pred = mu.mean(axis=0)
    nz = y > 0
    best = int(np.argmax(pred))
    out = {
        "version": version, "n": len(y), "structure": spec.structure_label,
        "M1_spearman": float(stats.spearmanr(pred, y).statistic),
        "M1_spearman_nonzero": float(stats.spearmanr(pred[nz], y[nz]).statistic),
        "M3_best_percentile": float(stats.percentileofscore(y, y[best], kind="weak")),
        "M6_deadzone_auc": float(roc_auc_score(y == 0.0, p_zero)) if 0 < (y == 0).sum() < len(y)
        else float("nan"),
        "by_ligand": {
            lig: float(stats.spearmanr(pred[m], y[m]).statistic)
            for lig in NEW_LIGANDS if (m := (ext["ligand"] == lig).to_numpy()).sum() > 2
        },
        "zeros": int((y == 0).sum()),
    }  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def section(version: int) -> str:
    r = json.loads((OUT / f"v{version}.json").read_text(encoding="utf-8"))
    lines = [
        "## Extended EDBO test (P1.9; run once)",
        "",
        f"The 256 runs of P(Ph)₂Cy and Cy-JohnPhos, predicted by the reference fit (version "
        f"{version}, structure `{r['structure']}`) from descriptors only, with the new "
        "ligands' random effects drawn from the prior. No pass level.",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| M1 Spearman ρ (256 runs) | {r['M1_spearman']:.2f} |",
        f"| M1 ρ on non-zero runs | {r['M1_spearman_nonzero']:.2f} |",
        f"| M3 measured percentile of the predicted best | {r['M3_best_percentile']:.0f} |",
        f"| M6 dead-zone AUC ({r['zeros']} zeros) | {r['M6_deadzone_auc']:.2f} |",
    ]
    lines += [f"| M1 ρ within {k} | {v:.2f} |" for k, v in r["by_ligand"].items()]
    return "\n".join([*lines, ""])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.validate.extended")
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    if not args.report_only:
        run(args.version)
    print(section(args.version))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
