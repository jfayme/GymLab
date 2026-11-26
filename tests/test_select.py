"""Structure selection (P1.6): the DataGuard boundary, the folds and the comparison rule."""

from __future__ import annotations

from pathlib import Path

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
