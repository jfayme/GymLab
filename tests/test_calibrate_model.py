"""Calibration model (P1.4): PyMC and JAX agree; censored likelihood; prior predictive."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")

import numpy as np
import pymc as pm
import pytensor.tensor as pt
from scipy import stats

from gymlab.calibrate.model import build_model, log_likelihood, model_spec, world_params
from gymlab.calibrate.prior_predictive import priors_sha256, simulate
from gymlab.calibrate.priors import load_priors
from gymlab.config import load_config
from gymlab.worlds.design import DesignEncoder, candidate_pool, synthetic_z_tables
from gymlab.worlds.sampler import sample_prior_params
from gymlab.worlds.truth import true_yield

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")
PRIORS = load_priors(CFG.chemistry)
ENC = DesignEncoder(CFG, synthetic_z_tables(CFG, seed=4))
POOL = ENC.encode(candidate_pool(CFG))


def test_pymc_and_jax_models_agree() -> None:
    spec = model_spec(CFG, ENC, PRIORS)
    with build_model(spec, PRIORS, POOL, pool=POOL):
        prior = pm.sample_prior_predictive(draws=4, random_seed=3).prior
    for i in range(4):
        draw = {k: prior[k].values[0, i] for k in prior.data_vars}
        jax_mu = true_yield(world_params(spec, draw), POOL)
        assert np.max(np.abs(draw["mu_pool"] - jax_mu)) < 1e-9


def test_censored_likelihood_matches_scipy() -> None:
    y = np.array([0.0, 0.0, 5.0, 50.0, 100.0])
    mu = np.array([0.5, 3.0, 4.0, 48.0, 98.0])
    sa, sr, lod = 1.0, 0.05, 1.0
    got = float(log_likelihood(y, pt.as_tensor(mu), sa, sr, lod).eval())
    sig = sa + sr * mu
    expected = (stats.norm.logcdf(lod, mu[0], sig[0]) + stats.norm.logcdf(lod, mu[1], sig[1])
                + stats.norm.logpdf(5.0, mu[2], sig[2]) + stats.norm.logpdf(50.0, mu[3], sig[3])
                + stats.norm.logsf(99.5, mu[4], sig[4]))  # fmt: skip
    # PyMC and scipy approximate the normal log-CDF differently (about 1e-8 apart)
    assert np.isclose(got, expected, rtol=1e-7)
    robust = float(log_likelihood(y, pt.as_tensor(mu), sa, sr, lod, robust=True).eval())
    t_minus_n = sum(stats.t.logpdf(v, 4, m, s) - stats.norm.logpdf(v, m, s)
                    for v, m, s in ((5.0, mu[2], sig[2]), (50.0, mu[3], sig[3])))  # fmt: skip
    assert np.isclose(robust - got, t_minus_n, rtol=1e-8)


def test_side_slopes_are_centred_on_turnover_slopes() -> None:
    deltas = []
    for seed in range(40):
        beta = np.asarray(sample_prior_params(CFG, ENC, seed).lfer.beta)
        deltas.append(beta[1] - beta[0])
    sd = float(np.std(np.concatenate(deltas)))
    assert 0.25 < sd < 0.5  # close to side_delta_sd = 0.375


def test_prior_predictive_summary_logic() -> None:
    mu = np.vstack([np.r_[np.zeros(30), np.full(60, 50.0), np.full(10, 100.0)]] * 3)
    pp = simulate(mu, np.full(3, 0.1), np.zeros(3), 1.0, np.random.default_rng(0))
    assert np.isclose(pp.pooled_zero_share, 0.3, atol=0.02)
    assert np.isclose(pp.pooled_above_99_share, 0.1, atol=0.03)
    assert not pp.checks["share above 99% <= 5%"]


def test_prior_predictive_report_is_current_and_passes() -> None:
    text = (ROOT / "reports" / "phase1_prior_predictive.md").read_text(encoding="utf-8")
    assert priors_sha256() in text, (
        "priors changed: rerun python -m gymlab.calibrate.prior_predictive"
    )
    assert "**Overall: PASS.**" in text
