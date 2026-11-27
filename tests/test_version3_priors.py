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
    raw = copy.deepcopy(load_priors(CFG.chemistry).raw)
    raw["random_effects"]["heavy_tail"] = {"ligand": 4.0}
    raw["random_effects"]["gp"] = {"factor": "ligand"}
    raw["beta"]["horseshoe"] = {"factor": "ligand", "p0": 1.0}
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

    p3 = sample_prior_params(CFG, ENC, 7, priors=v3_priors())
    assert p3.residual_nu == {"ligand": 4.0} and "ligand" in p3.residual_gp
    assert p3.residual_gp_f["ligand"].shape == (12,)
    p2a = sample_prior_params(CFG, ENC, 7)
    p2b = sample_prior_params(CFG, ENC, 7)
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
