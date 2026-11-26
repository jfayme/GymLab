"""Formulation validation protocol (P2.3): tiers and the adapted metrics, without sampling."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("rdkit")

from gymlab.validate.formulation_protocol import metrics, pool_frame
from gymlab.validate.metrics import Predictions


def test_the_test_tier_never_reaches_the_pool() -> None:
    pool = pool_frame()
    assert len(pool) == 607 and set(pool["tier"]) == {"pool"}
    assert set(pool["batch"]) == {"BB"}


def test_adapted_metrics_on_synthetic_predictions() -> None:
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 20, 200)  # synthetic H2, not the data
    val = np.ones(200, dtype=bool)
    val[:50] = False
    good = Predictions(mean=y + rng.normal(0, 0.1, 200), q05=y[val] - 1, q95=y[val] + 1,
                       p_zero=np.zeros(int(val.sum())))  # fmt: skip
    m = metrics(y, val, good)
    assert m["M1_spearman"] > 0.99 and m["M2_top5_recall"] >= 0.8
    assert m["M3_best_in_top5"] and m["M5_coverage90"] == 1.0 and m["M4_mae"] < 0.2
    bad = Predictions(mean=-y, q05=y[val] + 5, q95=y[val] + 6, p_zero=np.zeros(int(val.sum())))
    mb = metrics(y, val, bad)
    assert mb["M1_spearman"] < -0.99 and mb["M2_top5_recall"] == 0.0 and mb["M5_coverage90"] == 0.0
