"""The bounded noise form and matched censoring (D-075, change 2)."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytensor.tensor as pt

from gymlab.calibrate.noise import AFFINE, BOUNDED, names, sd
from gymlab.calibrate.priors import PriorSpec, load_priors
from gymlab.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")


def bounded_priors() -> PriorSpec:
    raw = copy.deepcopy(load_priors(CFG.chemistry).raw)
    raw["noise"] = {"form": "bounded", "lod": raw["noise"]["lod"],
                    "sigma_tot_lognormal": {"log_mu": float(np.log(8.0)), "log_sd": 0.4},
                    "noise_w_beta": {"a": 2.0, "b": 8.0}}  # fmt: skip
    return PriorSpec(raw)


def test_the_bounded_form_shrinks_towards_both_ends() -> None:
    mu = np.array([0.0, 25.0, 50.0, 75.0, 100.0])
    s = sd(mu, 10.0, 0.04, BOUNDED, 100.0)
    assert s[2] == 10.0 and np.isclose(s[0], 10.0 * 0.2) and np.isclose(s[4], s[0])
    assert s[1] == s[3] and s[1] < s[2]
    assert np.allclose(sd(mu, 3.0, 0.1, AFFINE), 3.0 + 0.1 * mu)  # version 2 unchanged
    assert names(BOUNDED) == ("sigma_tot", "noise_w")


def test_matched_censoring_treats_every_reading_below_the_limit_alike() -> None:
    from gymlab.calibrate.model import pointwise_log_likelihood

    y = np.array([0.0, 0.4, 0.9, 30.0, 99.7, 100.0])
    mu = pt.as_tensor(np.full(6, 20.0))
    kw = {"y_low": 0.0, "y_high": 100.0, "censor_high": 99.5}
    b = pointwise_log_likelihood(y, mu, 8.0, 0.1, 1.0, form=BOUNDED, **kw).eval()
    assert b[0] == b[1] == b[2]  # 0, 0.4 and 0.9 are all "below 1%"
    assert b[4] == b[5]  # 99.7 and 100: both at or above the censoring limit
    a = pointwise_log_likelihood(y, mu, 3.0, 0.1, 1.0, form=AFFINE, **kw).eval()
    assert a[0] != a[1]  # version 2: only exact zeros were censored


def test_the_model_and_prior_worlds_use_the_bounded_form() -> None:
    from gymlab.calibrate.model import build_model, model_spec
    from gymlab.worlds.design import DesignEncoder, candidate_pool, synthetic_z_tables
    from gymlab.worlds.sampler import sample_prior_params

    pr = bounded_priors()
    enc = DesignEncoder(CFG, synthetic_z_tables(CFG, seed=3))
    pool = enc.encode(candidate_pool(CFG).head(40))
    spec = model_spec(CFG, enc, pr)
    assert spec.noise_form == BOUNDED
    model = build_model(spec, pr, pool, y=np.linspace(0, 100, 40))
    free = {v.name for v in model.free_RVs}
    assert {"sigma_tot", "noise_w"} <= free and not {"sigma_abs", "sigma_rel"} & free
    p = sample_prior_params(CFG, enc, 5, priors=pr)
    assert p.noise.form == BOUNDED and 0.0 < p.noise.sigma_rel < 1.0
    rng = np.random.default_rng(0)
    from gymlab.worlds.measurement import measure

    mid = measure(np.full(4000, 50.0), p.noise, rng).value
    top = measure(np.full(4000, 99.0), p.noise, rng).value
    assert np.nanstd(top) < np.nanstd(mid)  # less scatter near full conversion
