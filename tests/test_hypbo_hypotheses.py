"""HypBO's HER hypotheses as card resources (P2.5): faithful, feasible, mapped to our factors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog

from gymlab.config import load_config
from gymlab.data.hypbo_hypotheses import SOURCE, contains, extract, load

ROOT = Path(__file__).resolve().parents[1]


def test_twelve_hypotheses_mapped_to_the_configuration() -> None:
    d = load()
    assert len(d["hypotheses"]) == 12 and len(d["scenarios"]) == 4
    cfg = load_config(ROOT / "configs" / "chemistry" / "her_photocatalysis.yaml")
    assert set(d["features"]) == set(cfg.factors)


@pytest.mark.parametrize("i", range(12))
def test_every_region_is_feasible_and_membership_agrees(i: int) -> None:
    h = load()["hypotheses"][i]
    bounds = list(zip(h["lb"], h["ub"], strict=True))
    res = linprog(np.zeros(10), A_ub=h["coeff_inequalities"], b_ub=h["const_inequalities"],
                  A_eq=h["coeff_equalities"], b_eq=h["const_equalities"], bounds=bounds,
                  method="highs")  # fmt: skip
    assert res.status == 0, h["name"]
    assert contains(h, res.x)[0], h["name"]


def test_yaml_matches_the_source_when_the_clone_is_present() -> None:
    if not SOURCE.exists():
        pytest.skip("external/HypBO not cloned")
    hyps = extract(SOURCE.read_text(encoding="utf-8"))
    assert [h["name"] for h in hyps] == [h["name"] for h in load()["hypotheses"]]
