"""Arm B's p0 sensitivity arm (PI, D-085): its fits, their pairing with the grid, the reading."""

from __future__ import annotations

from typing import Any

import pytest

import gymlab.audit.data_requirements as dr
import gymlab.audit.p0_sensitivity as ps


def test_the_arm_refits_the_grids_informative_worlds_at_p0_5() -> None:
    ts = ps.tasks()
    assert len(ts) == 4 * 2 * 2 * 10 == 160  # L × k × noise × seeds, at n = 400
    assert {t["p0"] for t in ts} == {5.0} and {t["n"] for t in ts} == {400}
    assert {t["k"] for t in ts} == {4, 8} and {t["L"] for t in ts} == set(dr.GRID["L"])
    keys = {dr.key_of(t) for t in ts}
    assert len(keys) == 160 and not keys & {dr.key_of(t) for t in dr.tasks("grid", 1.0)}
    # each world is its grid twin's: same seed, so the same rows and readings
    twins = {ps.world(t): dr.world_seed(t) for t in dr.tasks("grid", 1.0)}
    assert all(dr.world_seed(t) == twins[ps.world(t)] for t in ts)


def _rec(L: int, k: int, i: int, sign: float, accepted: bool = True, n: int = 400,
         noise: str = "low") -> dict[str, Any]:  # fmt: skip
    return {"L": L, "k": k, "n": n, "noise": noise, "i": i, "accepted": accepted,
            "sign_recall": sign}  # fmt: skip


def test_pairs_match_worlds_and_need_both_fits_accepted() -> None:
    base = [_rec(12, 4, 0, 0.25), _rec(12, 4, 1, 0.0), _rec(12, 4, 2, 0.5, accepted=False),
            _rec(12, 4, 0, 0.9, n=100), _rec(12, 1, 0, 1.0)]  # fmt: skip
    sens = [_rec(12, 4, 0, 0.5), _rec(12, 4, 1, 0.25, accepted=False), _rec(12, 4, 2, 0.75),
            _rec(12, 4, 3, 1.0)]  # fmt: skip
    got = ps.pairs(base, sens)
    assert [(a["i"], b["i"]) for a, b in got] == [(0, 0)]  # only world 0 has both accepted
    assert got[0][0]["n"] == 400  # never paired with another n's world


def test_the_reading_flags_p0_only_at_the_preregistered_margin() -> None:
    def pair(one: float, five: float) -> tuple[dict[str, Any], dict[str, Any]]:
        return _rec(12, 4, 0, one), _rec(12, 4, 0, five)

    r = ps.reading([pair(0.25, 0.375), pair(0.25, 0.375)])
    assert r["difference"] == pytest.approx(0.125) and r["sensitive"]
    r = ps.reading([pair(0.25, 0.3), pair(0.5, 0.5)])
    assert r["difference"] == pytest.approx(0.025) and not r["sensitive"]
    assert not ps.reading([])["sensitive"]  # no pair: nothing to read
