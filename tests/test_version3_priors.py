"""Version 3's priors (D-075): Student-t ligand corrections (change 3), the horseshoe on the
ligand slopes (change 4) and the GP correction over the ligand descriptors (change 6a)."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm

from gymlab.calibrate.priors import PriorSpec, load_priors
from gymlab.config import load_config
from gymlab.worlds.design import DesignEncoder, candidate_pool, synthetic_z_tables

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")
ENC = DesignEncoder(CFG, synthetic_z_tables(CFG, seed=3))


def v3_priors() -> PriorSpec:
    """Version 3's priors: the priors file since the switch (D-077)."""
    pr = load_priors(CFG.chemistry)
    assert pr.raw["noise"]["form"] == "bounded" and "horseshoe" in pr.raw["beta"]
    return pr


def v2_priors() -> PriorSpec:
    """Version 2's priors: the file without version 3's keys, with its affine noise priors
    (D-036; in git history before the switch)."""
    raw = copy.deepcopy(load_priors(CFG.chemistry).raw)
    del raw["random_effects"]["heavy_tail"], raw["random_effects"]["gp"], raw["beta"]["horseshoe"]
    raw["noise"] = {"sigma_abs_lognormal": {"log_mu": 0.405, "log_sd": 0.7},
                    "sigma_rel_lognormal": {"log_mu": -3.0, "log_sd": 0.7}, "lod": 1.0}  # fmt: skip
    return PriorSpec(raw)


def test_the_model_has_the_version3_priors_and_samples() -> None:
    from gymlab.calibrate.model import build_model, model_spec

    pr = v3_priors()
    spec = model_spec(CFG, ENC, pr)
    assert dict(spec.heavy_tail) == {"ligand": 4.0} and spec.horseshoe is not None
    assert spec.gp_residual is not None and len(spec.gp_residual[1]) == 12
    pool = ENC.encode(candidate_pool(CFG).head(60))
    model = build_model(spec, pr, pool, pool=pool)
    free = {v.name for v in model.free_RVs}
    assert {"hs_tau_ligand", "hs_lambda_ligand", "gp_eta_ligand", "gp_ell_ligand"} <= free
    assert type(model["re_ligand"].owner.op).__name__.startswith("StudentT")
    with model:
        prior = pm.sample_prior_predictive(draws=20, random_seed=1).prior
    mu = prior["mu_pool"].values[0]
    assert np.isfinite(mu).all() and (mu >= 0).all() and (mu <= 100.0 + 1e-9).all()


def test_prior_worlds_carry_the_gp_part_and_version2_is_untouched() -> None:
    from gymlab.worlds.sampler import sample_prior_params

    p3 = sample_prior_params(CFG, ENC, 7)  # the priors file: version 3
    assert p3.residual_nu == {"ligand": 4.0} and "ligand" in p3.residual_gp
    assert p3.residual_gp_f["ligand"].shape == (12,)
    p2a = sample_prior_params(CFG, ENC, 7, priors=v2_priors())
    p2b = sample_prior_params(CFG, ENC, 7, priors=v2_priors())
    assert not p2a.residual_gp and not p2a.residual_nu
    assert np.array_equal(np.asarray(p2a.lfer.beta), np.asarray(p2b.lfer.beta))
    assert np.allclose(np.asarray(p3.lfer.alpha), np.asarray(p2a.lfer.alpha))


def test_a_new_ligand_inherits_the_gp_part_of_its_neighbours() -> None:
    from gymlab.worlds.ligands import swap_residuals
    from gymlab.worlds.sampler import sample_prior_params

    p = sample_prior_params(CFG, ENC, 11, priors=v3_priors())
    old = list(ENC.z_tables["ligand"].index)
    z_old = ENC.z_tables["ligand"]
    twin = z_old.iloc[[3]].set_axis(["kraken:twin"])  # same descriptors as ligand 3
    far = (z_old.iloc[[3]] + 50.0).set_axis(["kraken:far"])
    entries = [*old[:2], "kraken:twin", "kraken:far"]
    out = swap_residuals(p, "ligand", old, entries, entries, 11, z_old, pd.concat([twin, far]))
    cat = p.process_index("cat")
    tau = p.residual_tau["ligand"]
    # the twin's GP mean is ligand 3's GP value (conditional variance ~0); the rest is its own
    # Student-t correction at scale tau
    assert abs(out.level_effects["ligand"][2, cat] - p.residual_gp_f["ligand"][3]) < 8 * tau + 1e-6
    assert np.array_equal(out.level_effects["ligand"][:2], p.level_effects["ligand"][:2])
    assert np.isfinite(out.level_effects["ligand"][3, cat])


def test_the_extended_test_extends_every_standardised_part_of_a_new_ligand() -> None:
    """P1.9 under version 3 (D-077): new ligands get Student-t corrections, pair rows and GP
    latents; the old values stay; the stored GP values are recomputed. With the new levels last,
    the Cholesky factor's leading block is the old levels' own factor, so the old GP values are
    unchanged and the new ones are conditional draws."""
    from gymlab.validate.extended import extend_new_levels
    from gymlab.worlds.sampler import gp_kernel

    rng = np.random.default_rng(0)
    s = 6
    draws = {"re_ligand": rng.normal(size=(s, 12)), "re_ligand_base": rng.normal(size=(s, 12, 4)),
             "gp_raw_ligand": rng.normal(size=(s, 12)), "gp_ligand": rng.normal(size=(s, 12)),
             "re_base": rng.normal(size=(s, 4)), "tau_ligand": rng.uniform(size=s)}  # fmt: skip
    out = extend_new_levels(draws, "ligand", 2, np.random.default_rng(1), nu=4.0)
    assert out["re_ligand"].shape == (s, 14) and out["gp_raw_ligand"].shape == (s, 14)
    assert out["re_ligand_base"].shape == (s, 14, 4) and "gp_ligand" not in out
    assert np.array_equal(out["re_ligand"][:, :12], draws["re_ligand"])
    assert np.array_equal(out["re_base"], draws["re_base"])  # other factors untouched
    x = np.random.default_rng(2).normal(size=(14, 20))
    k = gp_kernel(x, x, 0.5, 4.0) + 1e-6 * np.eye(14)
    old = gp_kernel(x[:12], x[:12], 0.5, 4.0) + 1e-6 * np.eye(12)
    raw = out["gp_raw_ligand"][0]
    assert np.allclose((np.linalg.cholesky(k) @ raw)[:12], np.linalg.cholesky(old) @ raw[:12])
