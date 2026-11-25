"""Reference trajectories (P0.7): bounds logic, and the published SI statistics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from scipy import stats

from gymlab.validate.reference import batch_curves, gp_ei_long, human_long

ROOT = Path(__file__).resolve().parents[1]
HAVE_DATA = (ROOT / "data" / "raw" / "shields_reference").exists()


def test_bounds_for_a_player_who_stops_early() -> None:
    batches = [(i // 5) + 1 for i in range(100)]
    bo = pd.DataFrame({"run": [0] * 100, "experiment": range(1, 101),
                       "batch": batches, "best_so_far": [50.0] * 100})  # fmt: skip
    human = pd.DataFrame({"player": [0] * 10, "batch": [1] * 5 + [2] * 5,
                          "best_so_far": [10.0] * 5 + [30.0] * 5})  # fmt: skip
    c = batch_curves(bo, human, ceiling=100.0).set_index("batch")
    assert c.loc[2, "human_raw_mean"] == 30.0
    assert pd.isna(c.loc[3, "human_raw_mean"])
    assert c.loc[20, "human_lower_mean"] == 30.0
    assert c.loc[3, "human_upper_mean"] == 100.0


@pytest.mark.data
@pytest.mark.skipif(not HAVE_DATA, reason="data/raw not populated")
def test_published_statistics_are_reproduced() -> None:
    bo, human = gp_ei_long(), human_long()
    best_h = human.groupby("player")["best_so_far"].max()
    assert int((best_h >= 99.0).sum()) == 28  # Shields SI p. 82
    assert int((best_h >= 95.0).sum()) == 32
    assert bool((bo.groupby("run")["best_so_far"].max() >= 100.0).all())
    h1 = human[human.batch == 1].groupby("player")["best_so_far"].max()
    b1 = bo[bo.batch == 1].groupby("run")["best_so_far"].max()
    t, p = stats.ttest_ind(h1, b1, equal_var=False)
    assert round(float(t), 2) == 2.99 and round(float(p), 4) == 0.0035  # SI p. 83
