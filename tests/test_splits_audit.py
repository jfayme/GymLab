"""Fixed splits and the marginal data audit (P0.6)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gymlab.validate.audit import histogram, outcome_summary
from gymlab.validate.splits import COMPONENTS, SPLITS, hypbo_bb_test_split, is_control, read_split

ROOT = Path(__file__).resolve().parents[1]


def _fake_bb(n: int = 677, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.uniform(0, 2, size=(n, len(COMPONENTS))), columns=COMPONENTS)
    controls = rng.choice(n, size=80, replace=False)
    others = [c for c in COMPONENTS if c not in ("P10-MIX1", "L-Cysteine-100gL")]
    frame.loc[controls, others] = 0.0
    return frame


def test_split_is_seeded_stratified_and_about_ten_percent() -> None:
    bb = _fake_bb()
    first, second = hypbo_bb_test_split(bb), hypbo_bb_test_split(bb)
    assert first == second
    assert first == sorted(set(first))
    assert abs(len(first) / len(bb) - 0.10) < 0.01
    control = is_control(bb).to_numpy()
    assert 0 < control[first].sum() < len(first)
    fifths = (np.asarray(first) * 5) // len(bb)
    assert set(fifths.tolist()) == {0, 1, 2, 3, 4}
    assert hypbo_bb_test_split(bb, seed=1) != first


def test_split_refuses_outcomes() -> None:
    bb = _fake_bb().assign(Target=1.0)
    with pytest.raises(ValueError, match="inputs only"):
        hypbo_bb_test_split(bb)


def test_outcome_summary_and_histogram() -> None:
    y = pd.Series([0.0, 0.0, 5.0, 10.0, 100.0])
    s = outcome_summary(y)
    assert s["zeros"] == 2 and s["n"] == 5 and s["q100"] == 100.0
    h = histogram(y, [0, 1e-9, 50, 100])
    assert [c for _, c in h] == [2, 2, 1]


@pytest.mark.data
def test_committed_split_matches_the_data() -> None:
    path = ROOT / "data" / "raw" / "hypbo" / "her_data_combined.csv"
    if not path.exists():
        pytest.skip("data/raw not populated")
    comb = pd.read_csv(path)
    bb = comb[comb["Who"] == "BB"].reset_index(drop=True)
    assert read_split(SPLITS / "hypbo_bb_test.json") == hypbo_bb_test_split(bb[COMPONENTS])
