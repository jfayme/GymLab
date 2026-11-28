"""Calibration model (P1.4): PyMC and JAX agree; censored likelihood; prior predictive."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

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
# Shields' reporting convention, passed explicitly since D-056 (no silent default)
SHIELDS_CENSOR = {"y_low": 0.0, "y_high": 100.0, "censor_high": 99.5}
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
    got = float(log_likelihood(y, pt.as_tensor(mu), sa, sr, lod, **SHIELDS_CENSOR).eval())
    sig = sa + sr * mu
    expected = (stats.norm.logcdf(lod, mu[0], sig[0]) + stats.norm.logcdf(lod, mu[1], sig[1])
                + stats.norm.logpdf(5.0, mu[2], sig[2]) + stats.norm.logpdf(50.0, mu[3], sig[3])
                + stats.norm.logsf(99.5, mu[4], sig[4]))  # fmt: skip
    # PyMC and scipy approximate the normal log-CDF differently (about 1e-8 apart)
    assert np.isclose(got, expected, rtol=1e-7)
    robust = float(
        log_likelihood(y, pt.as_tensor(mu), sa, sr, lod, robust=True, **SHIELDS_CENSOR).eval()
    )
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
    # identical draws: 30% inactive in every world, so the prior is not open about sparsity
    assert pp.checks["few dead worlds"] and pp.checks["few saturated worlds"]
    assert not pp.checks["open about sparsity"]


def test_prior_predictive_universal_rules() -> None:
    rng = np.random.default_rng(1)
    share = np.linspace(0.0, 0.9, 40)  # worlds from fully active to 90% inactive
    mu = np.array([np.where(rng.random(200) < s, 0.0, 60.0) for s in share])
    pp = simulate(mu, np.full(40, 0.1), np.zeros(40), 1.0, rng)
    assert all(pp.checks.values())
    dead = np.vstack([mu[:30], np.zeros((10, 200))])  # a quarter of the worlds dead
    assert not simulate(dead, np.full(40, 0.1), np.zeros(40), 1.0, rng).checks["few dead worlds"]
    own = simulate(dead, np.full(40, 0.1), np.zeros(40), 1.0, rng, {"dead_draws_max": 0.3})
    assert own.checks["few dead worlds"]  # a chemistry may set its own limits, with a reason


def test_lifecycle_slopes_default_to_the_catalyst_components() -> None:
    from gymlab.calibrate.priors import process_descriptors

    names = ENC.descriptor_names
    got = process_descriptors(CFG, PRIORS.raw["beta"], names)
    ligand = [f"ligand.{d}" for d in CFG.factors["ligand"].descriptors or []]
    assert len(ligand) == 20  # version 3: the ligand's candidates, under the horseshoe (D-075)
    assert got == {"dec": ligand}  # the catalyst component's descriptors (D-051)
    explicit = {"process_descriptors": {"dec": ["base.anion_volume"]}}
    assert process_descriptors(CFG, explicit, names) == {"dec": ["base.anion_volume"]}
    factors = {k: f.model_copy(update={"catalyst": False}) for k, f in CFG.factors.items()}
    unmarked = CFG.model_copy(update={"factors": factors})
    assert process_descriptors(unmarked, {}, names) == {}  # nothing marked: every descriptor


def test_prior_predictive_report_is_current_and_passes() -> None:
    from gymlab.calibrate.prior_predictive import report_path

    text = report_path("shields_direct_arylation").read_text(encoding="utf-8")
    assert priors_sha256() in text, (
        "priors changed: rerun python -m gymlab.calibrate.prior_predictive"
    )
    assert "**Overall: PASS.**" in text


def test_log_ndtr_is_accurate_in_both_tails() -> None:
    from gymlab.calibrate.model import log_ndtr

    x = np.array([-40.0, -12.0, -5.01, -4.99, -1.0, 0.0, 2.0, 8.0])
    got = log_ndtr(x).eval()
    assert np.allclose(got, stats.norm.logcdf(x), rtol=1e-6, atol=1e-12)


STRUCTURES = [
    {"product_inhibition": True},
    {"off_cycle": "base"},
    {"matching": (("ligand", "base"), ("base", "solvent"))},
    {"template": "T2"},
    {"product_inhibition": True, "off_cycle": "base", "matching": (("ligand", "base"),)},
]


def test_pymc_and_jax_models_agree_for_every_structure() -> None:
    """P1.6: each structural option gives the same yields in the PyMC graph and the world."""
    base = model_spec(CFG, ENC, PRIORS)
    for changes in STRUCTURES:
        spec = base.with_structure(**changes)
        with build_model(spec, PRIORS, POOL, pool=POOL):
            prior = pm.sample_prior_predictive(draws=3, random_seed=5).prior
        for i in range(3):
            draw = {k: prior[k].values[0, i] for k in prior.data_vars}
            jax_mu = true_yield(world_params(spec, draw), POOL)
            assert np.max(np.abs(draw["mu_pool"] - jax_mu)) < 1e-8, spec.structure_label


def test_pointwise_likelihood_sums_to_the_total() -> None:
    from gymlab.calibrate.model import pointwise_log_likelihood

    y = np.array([0.0, 3.0, 50.0, 100.0, 0.0])
    mu = pt.as_tensor(np.array([0.5, 4.0, 48.0, 98.0, 2.0]))
    each = pointwise_log_likelihood(y, mu, 1.0, 0.05, 1.0, **SHIELDS_CENSOR).eval()
    assert each.shape == (5,)
    assert np.isclose(
        each.sum(), float(log_likelihood(y, mu, 1.0, 0.05, 1.0, **SHIELDS_CENSOR).eval())
    )


def test_a_configuration_without_temperature_runs() -> None:
    """P1.11: grids such as Perera's Suzuki or Ahneman's Buchwald-Hartwig vary no temperature.
    The model then has no Arrhenius terms or activation energies, and model and world agree."""
    factors = {k: v for k, v in CFG.factors.items() if k != "temperature"}
    cfg = CFG.model_copy(update={"factors": factors})
    enc = DesignEncoder(cfg, synthetic_z_tables(cfg, seed=4))
    pool = enc.encode(candidate_pool(cfg))
    spec = model_spec(cfg, enc, PRIORS)
    assert not spec.has_temperature and np.all(pool.temperature == spec.t_ref_c)
    with build_model(spec, PRIORS, pool, pool=pool) as m:
        assert "energy" not in [v.name for v in m.free_RVs]
        prior = pm.sample_prior_predictive(draws=3, random_seed=9).prior
    for i in range(3):
        draw = {k: prior[k].values[0, i] for k in prior.data_vars}
        assert np.max(np.abs(draw["mu_pool"] - true_yield(world_params(spec, draw), pool))) < 1e-9


def test_lifecycle_modules_with_time_and_loading_agree_with_the_world() -> None:
    """P1.12: with time (flow residence time in s) and loading as factors, activation or
    second-order deactivation in closed form; model and world agree."""
    import copy

    from gymlab.calibrate.priors import PriorSpec
    from gymlab.config.schema import Factor

    factors = dict(CFG.factors)
    factors["res_time"] = Factor(role="condition", unit="s", range=(60.0, 600.0))
    factors["catalyst_loading"] = Factor(role="amount", unit="mol%", range=(0.5, 2.5))
    cfg = CFG.model_copy(update={"factors": factors})
    enc = DesignEncoder(cfg, synthetic_z_tables(cfg, seed=4))
    designs = candidate_pool(cfg).sample(300, random_state=0)
    pool = enc.encode(designs)
    assert np.allclose(pool.time_h, designs["res_time"].to_numpy() / 3600.0)
    raw = copy.deepcopy(PRIORS.raw)
    raw["structure"]["activation"] = {"alpha": {"mu": 2.0, "sd": 1.0}}
    raw["structure"]["deactivation_2nd"] = {"alpha": {"mu": 0.0, "sd": 1.0}}
    pr = PriorSpec(raw)
    base = model_spec(cfg, enc, pr)
    assert abs(base.loading_ref - 0.5 * 5**0.5) < 1e-6  # median of 5 geometric levels (6 d.p.)
    for changes in ({}, {"activation": True}, {"deactivation_2nd": True}):
        spec = base.with_structure(**changes)
        with build_model(spec, pr, pool, pool=pool):
            prior = pm.sample_prior_predictive(draws=3, random_seed=6).prior
        for i in range(3):
            draw = {k: prior[k].values[0, i] for k in prior.data_vars}
            jax_mu = true_yield(world_params(spec, draw), pool)
            assert np.max(np.abs(draw["mu_pool"] - jax_mu)) < 1e-8, spec.structure_label


def test_sbc_results_are_kept_per_model_version() -> None:
    """A version must not resume from an earlier version's simulations (D-052, D-075)."""
    from gymlab.calibrate.sbc import report_name, results_path

    assert (
        results_path("shields_direct_arylation", 50).name
        == "shields_direct_arylation_v3_ncal50.jsonl"
    )
    assert results_path("toy_two_substrate", 50).name == "toy_two_substrate_ncal50.jsonl"
    assert report_name() == "phase1_sbc_v3.md"


def test_a_version_3_near_miss_is_refitted_once_at_double_length(monkeypatch: Any) -> None:
    """D-080: R-hat up to 1.05 and at most two divergences: one refit with twice the tuning and
    kept draws, judged by the unchanged rule. A far miss, version 2 and fold fits do not."""
    import contextlib
    import types

    import gymlab.calibrate.fit as F
    from gymlab.calibrate.fit import Diagnostics

    calls: list[dict[str, Any]] = []

    class FakeModel(contextlib.nullcontext):  # type: ignore[type-arg]
        free_RVs: tuple[Any, ...] = ()

    def sample(**kw: Any) -> Any:
        calls.append(kw)
        return types.SimpleNamespace(attrs={})

    monkeypatch.setattr(F, "build_model", lambda *a, **k: FakeModel())
    monkeypatch.setattr(F.pm, "sample", sample)
    guard = types.SimpleNamespace(check_fit_rows=lambda rows: None)
    enc = types.SimpleNamespace(z=np.zeros((5, 1)))

    def run(first: Diagnostics, version: int = 3, **kw: Any) -> tuple[Any, Diagnostics]:
        calls.clear()
        seq = iter([first, Diagnostics(1.004, 2000.0, 2000.0, 0, 0.9)])
        monkeypatch.setattr(F, "diagnose", lambda idata, names, exact=False: next(seq))
        spec = types.SimpleNamespace(protocol_version=version)
        return F.fit(spec, None, guard, list(range(5)), enc, np.zeros(5), seed=1, **kw)  # type: ignore[arg-type]

    idata, d = run(Diagnostics(1.015, 900.0, 900.0, 1, 0.9))  # near miss
    assert d.accepted and len(calls) == 2
    assert calls[1]["draws"] == 2000 and calls[1]["tune"] == 2000 and calls[1]["random_seed"] == 2
    assert "D-080" in idata.attrs["gymlab_retry"]
    _, d = run(Diagnostics(1.08, 900.0, 900.0, 0, 0.9))  # far miss: no refit
    assert not d.accepted and len(calls) == 1
    _, d = run(Diagnostics(1.015, 900.0, 900.0, 0, 0.9), version=2)  # version 2: as before
    assert not d.accepted and len(calls) == 1
    _, d = run(Diagnostics(1.015, 900.0, 900.0, 0, 0.9), refit_near_miss=False)  # fold fits
    assert not d.accepted and len(calls) == 1
    assert not Diagnostics(1.004, 2000.0, 2000.0, 0, 0.9).near_miss  # accepted is no miss
    assert not Diagnostics(1.02, 2000.0, 2000.0, 3, 0.9).near_miss  # three divergences
