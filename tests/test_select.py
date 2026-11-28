"""Structure selection (P1.6): the DataGuard boundary, the folds and the comparison rule."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gymlab.calibrate.fit import Diagnostics
from gymlab.calibrate.guard import DataGuard, ForbiddenRowsError
from gymlab.calibrate.model import model_spec
from gymlab.calibrate.priors import load_priors
from gymlab.calibrate.select import Score, candidates, compare, kfold_folds, select
from gymlab.config import load_config
from gymlab.worlds.design import DesignEncoder, candidate_pool, synthetic_z_tables

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")
PRIORS = load_priors(CFG.chemistry)
ENC = DesignEncoder(CFG, synthetic_z_tables(CFG, seed=4))
OK = Diagnostics(1.0, 1000.0, 1000.0, 0, 0.9)
BAD = Diagnostics(1.05, 100.0, 100.0, 3, 0.9)


def test_candidates_follow_the_configuration() -> None:
    spec = model_spec(CFG, ENC, PRIORS)
    names = [c.name for c in candidates(CFG, spec, PRIORS)]
    # T2 is opt-in (the configuration fixes T1; D-039)
    assert names == ["product_inhibition", "off_cycle:base", "matching:ligand-base",
                     "matching:base-solvent"]  # fmt: skip


def test_selection_refuses_rows_outside_the_calibration_tier() -> None:
    """No fit runs on validation or test rows: the guard stops select() before any sampling."""
    pool = candidate_pool(CFG)
    guard = DataGuard.build("shields", calibration=range(50), validation=range(50, 1728))
    rows = [*range(49), 60]  # one validation row
    enc = ENC.encode(pool.iloc[rows])
    with pytest.raises(ForbiddenRowsError):
        select(CFG, model_spec(CFG, ENC, PRIORS), PRIORS, guard, rows, enc, np.zeros(50), seed=1)


def test_kfold_partition_is_seeded_and_balanced() -> None:
    f = kfold_folds(53, seed=7)
    assert np.array_equal(f, kfold_folds(53, seed=7))
    assert not np.array_equal(f, kfold_folds(53, seed=8))
    counts = np.bincount(f)
    assert len(counts) == 10 and counts.max() - counts.min() <= 1


def test_comparison_rule() -> None:
    n = 50
    base = Score("base", "loo", np.zeros(n), 0.0, OK)
    rng = np.random.default_rng(0)
    big = Score("c", "loo", np.full(n, 0.2) + rng.normal(0, 0.05, n), 0.0, OK)  # Δ ≈ 10, SE ≈ 0.4
    assert compare(base, big, "c").kept
    noisy = Score("c", "loo", 0.2 + np.tile([1.0, -1.0], n // 2), 0.0, OK)  # Δ = 10, SE ≈ 7.1
    assert not compare(base, noisy, "c").kept
    small = Score("c", "loo", np.full(n, 0.05), 0.0, OK)  # Δ = 2.5 < 4
    assert not compare(base, small, "c").kept
    rejected = Score("c", "loo", np.full(n, 1.0), 0.0, BAD, ok=False)
    cmp = compare(base, rejected, "c")
    assert not cmp.kept and "failed" in cmp.reason
    bad_base = Score("base", "kfold", np.zeros(n), float("nan"), BAD, ok=False)
    assert not compare(bad_base, big, "c").kept


def test_lifecycle_modules_become_candidates_when_inferred() -> None:
    from gymlab.config.schema import ModuleSetting

    infer = ModuleSetting(mode="infer")
    modules = CFG.modules.model_copy(update={"activation": infer, "deactivation_2nd": infer})
    cfg = CFG.model_copy(update={"modules": modules})
    names = [c.name for c in candidates(cfg, model_spec(cfg, ENC, PRIORS), PRIORS)]
    assert {"activation", "deactivation_2nd"} <= set(names)


def test_a_failed_fold_fit_is_refitted_once_at_double_length(monkeypatch: Any) -> None:
    """D-052: in version 1, failed base folds left selection degenerate in 27 of 52 subsamples."""
    import types

    import gymlab.calibrate.select as sel
    from gymlab.calibrate.fit import Diagnostics

    calls: list[dict[str, Any]] = []

    def fake_fit(spec: Any, priors: Any, guard: Any, rows: Any, enc: Any, y: Any, seed: int,
                 train: Any, **kw: Any) -> Any:  # fmt: skip
        calls.append(kw)
        first_try = kw["draws"] == sel.CV_FIT["draws"]
        bad = first_try and seed % 2 == 0  # even folds fail at the light setting
        diag = Diagnostics(1.2 if bad else 1.0, 500.0, 500.0, 0, 0.6)
        ll = types.SimpleNamespace(values=np.zeros((1, 4, len(rows))))
        return types.SimpleNamespace(log_likelihood={"y": ll}), diag

    monkeypatch.setattr(sel, "fit", fake_fit)
    folds = np.array([0, 0, 1, 1, 2, 2])
    spec = types.SimpleNamespace(structure_label="base")
    score = sel.kfold_score(spec, None, None, list(range(6)), None, np.zeros(6), 10, folds)  # type: ignore[arg-type]
    assert score.ok  # every failed fold passed on its refit
    assert sum(c["draws"] == sel.CV_REFIT["draws"] for c in calls) == 2  # folds 0 and 2


def test_scores_from_different_estimators_are_not_compared() -> None:
    from gymlab.calibrate.fit import Diagnostics
    from gymlab.calibrate.select import Score, compare

    d = Diagnostics(1.0, 500.0, 500.0, 0, 0.6)
    base = Score("base", "kfold", np.zeros(5), float("nan"), d)
    cand = Score("x", "loo", np.ones(5), 0.0, d)
    cmp = compare(base, cand, "x")
    assert not cmp.kept and np.isnan(cmp.delta)


def test_selection_records_keep_screened_gates() -> None:
    """A gate kept by selection must reach the record, or the reference fit would drop it."""
    import json
    import types

    from gymlab.calibrate.fit import Diagnostics
    from gymlab.calibrate.select import Selection
    from gymlab.validate.sensitivity import structure_of

    gate = ("ligand.vmin", -1.0, ("cat",), 0.3, 0.5)
    spec = types.SimpleNamespace(
        matching=(),
        product_inhibition=False,
        off_cycle=None,
        template="T1",
        extra_gates=(gate,),
        structure_label="g",
    )
    sel = Selection(spec, None, Diagnostics(1.0, 500.0, 500.0, 0, 0.6))  # type: ignore[arg-type]
    rec = {"selection": json.loads(json.dumps(sel.summary(), default=float))}
    assert structure_of(rec)["extra_gates"] == (gate,)


def _posterior(beta: np.ndarray, n_rows: int) -> Any:
    import types

    ll = types.SimpleNamespace(values=np.zeros((1, beta.shape[1], n_rows)))
    return types.SimpleNamespace(posterior={"beta": types.SimpleNamespace(values=beta)},
                                 log_likelihood={"y": ll})  # fmt: skip


def test_selected_descriptors_use_the_80_percent_interval_and_keep_at_most_four() -> None:
    """D-078: a slope is selected when its 80% central interval excludes zero; at most four,
    by absolute posterior median, returned in the configuration's order."""
    from gymlab.calibrate.select import SELECTED_MAX, selected_descriptors

    spec = model_spec(CFG, ENC, PRIORS)
    p, m = len(spec.processes), len(spec.descriptor_names)
    beta = np.random.default_rng(0).normal(0.0, 0.05, size=(2, 200, p, m))
    cat = spec.pidx("cat")
    strong = {3: 1.0, 7: -0.8, 10: 0.6, 12: 0.5, 15: 0.3}  # five clear slopes
    for col, b in strong.items():
        beta[..., cat, col] += b
    beta[..., spec.pidx("side"), 1] += 2.0  # the side process does not count
    got = selected_descriptors(spec, _posterior(beta, 5))
    assert SELECTED_MAX == 4 and len(got) == 4
    assert got == [spec.descriptor_names[c] for c in (3, 7, 10, 12)]  # 15 is the weakest
    noise = np.random.default_rng(1).normal(0.0, 0.05, size=beta.shape)
    assert selected_descriptors(spec, _posterior(noise, 5)) == []  # nothing clear: no screen


def test_the_slope_summary_is_the_interval_the_selection_reads() -> None:
    """D-081: each descriptor's turnover slope as its 10% quantile, median and 90% quantile, the
    interval D-078's selection reads; the side process does not count."""
    from gymlab.calibrate.select import selected_descriptors, slope_summary

    spec = model_spec(CFG, ENC, PRIORS)
    p, m = len(spec.processes), len(spec.descriptor_names)
    beta = np.random.default_rng(2).normal(0.0, 0.05, size=(2, 200, p, m))
    beta[..., spec.pidx("cat"), 4] += 0.7
    beta[..., spec.pidx("side"), 6] += 2.0
    s = slope_summary(spec, _posterior(beta, 5))
    assert list(s) == list(spec.descriptor_names)
    b = beta[..., spec.pidx("cat"), 4].ravel()
    assert s[spec.descriptor_names[4]] == pytest.approx(tuple(np.quantile(b, [0.1, 0.5, 0.9])))
    assert all(lo <= med <= hi for lo, med, hi in s.values())
    clear = [r for r, (lo, _, hi) in s.items() if lo > 0.0 or hi < 0.0]
    assert selected_descriptors(spec, _posterior(beta, 5)) == clear == [spec.descriptor_names[4]]


def test_on_selected_screens_what_the_base_fit_selects_in_each_fold(monkeypatch: Any) -> None:
    """D-078: with ``on: selected`` the screen runs after the base fit, on what it selects; each
    training fold re-screens on what that fold's own base fit selects. Fits are stubbed."""
    import gymlab.calibrate.select as sel
    from gymlab.audit.selection_recovery import gate_only

    cfg = gate_only(CFG)
    assert cfg.operators["threshold"].on == "selected"
    spec = model_spec(cfg, ENC, PRIORS)
    gated = "ligand.nbo_lp_P_e_boltz"
    col = spec.descriptor_names.index(gated)
    pool = candidate_pool(cfg)
    rows = sorted(int(r) for r in np.random.default_rng(0).choice(len(pool), 60, replace=False))
    e = ENC.encode(pool.iloc[rows])
    y = np.where(e.z[:, col] < 0.0, 60.0, 0.0) + np.random.default_rng(1).uniform(0, 5, 60)
    shape = (1, 80, len(spec.processes), len(spec.descriptor_names))
    beta = np.random.default_rng(2).normal(0.0, 0.05, size=shape)
    beta[..., spec.pidx("cat"), col] += 1.0  # every base fit selects the cliff's descriptor
    fits: list[tuple[str, int | None]] = []

    def fake_fit(s: Any, priors: Any, guard: Any, rows_: Any, enc: Any, y_: Any, seed: int,
                 train: Any = None, **kw: Any) -> Any:  # fmt: skip
        guard.check_fit_rows(rows_)
        fits.append((s.structure_label, None if train is None else int(np.sum(train))))
        return _posterior(beta, len(rows_)), OK

    monkeypatch.setattr(sel, "fit", fake_fit)
    monkeypatch.setattr(sel, "loo_score", lambda idata, name, diag, s, enc, yy: Score(
        name, "loo", np.zeros(len(yy)), 0.0, diag))  # fmt: skip
    others = sorted(set(range(len(pool))) - set(rows))
    guard = DataGuard.build("selected_test", calibration=rows, validation=others)
    out = select(cfg, spec, PRIORS, guard, rows, e, y, seed=3)
    assert out.selected == [gated] and out.summary()["selected"] == [gated]
    assert out.method == "kfold" and [c.candidate for c in out.comparisons] == [f"gate:{gated}-"]
    fold_labels = [label for label, n in fits if n is not None]
    assert fold_labels.count("base") >= 10  # the base folds, which record their selection
    assert fold_labels.count(f"gate:{gated}-") == 10  # re-screened and gated in every fold


def test_on_selected_needs_the_base_fit_and_screens_nothing_when_nothing_is_selected() -> None:
    from gymlab.calibrate.select import gate_candidates

    spec = model_spec(CFG, ENC, PRIORS)
    pool = candidate_pool(CFG)
    e = ENC.encode(pool.iloc[:60])
    y = np.r_[np.zeros(30), np.full(30, 60.0)]
    with pytest.raises(ValueError, match="selected"):
        gate_candidates(CFG, spec, PRIORS, e, y, seed=1)  # the screen needs the base fit first
    assert gate_candidates(CFG, spec, PRIORS, e, y, seed=1, selected=[]) == []
