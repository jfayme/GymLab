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
