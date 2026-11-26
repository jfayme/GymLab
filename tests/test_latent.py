"""Latent-state solvers (P2.1) against hand-calculated cases."""

from __future__ import annotations

import numpy as np

from gymlab.kinetics.latent import AcidSystem, ionic_strength, light_shares, solve_ph

ACETIC = AcidSystem("acetic acid", (4.76,), 0)
CYSTEINE = AcidSystem("cysteine", (1.71, 8.33, 10.78), +1)  # pKa values for this test only
CARBONATE = AcidSystem("carbonic acid", (6.35, 10.33), 0)


def test_strong_acid_base_and_water() -> None:
    ph = solve_ph(np.array([0.01, 0.0, 0.0]), np.array([0.0, 0.001, 0.0]))
    assert np.allclose(ph, [12.0, 3.0, 7.0], atol=1e-4)


def test_weak_acid_matches_the_quadratic() -> None:
    c, ka = 0.1, 10**-4.76
    h = (-ka + np.sqrt(ka * ka + 4 * ka * c)) / 2  # water neglected (h >> 1e-7)
    ph = solve_ph(np.array(0.0), np.array(0.0), [ACETIC], [np.array(c)])
    assert abs(ph - (-np.log10(h))) < 1e-6 and abs(ph - 2.88) < 0.01


def test_half_neutralised_buffer_sits_at_the_pka() -> None:
    # 0.1 M acetic acid + 0.05 M NaOH: [A-] = 0.05 + h - Kw/h, [HA] = 0.05 - h + Kw/h
    ph = float(solve_ph(np.array(0.05), np.array(0.0), [ACETIC], [np.array(0.1)]))
    h = 10**-ph
    expected = 4.76 + np.log10((0.05 + h - 1e-14 / h) / (0.05 - h + 1e-14 / h))
    assert abs(ph - expected) < 1e-9 and abs(ph - 4.76) < 0.001


def test_zwitterion_at_its_isoelectric_point() -> None:
    ph = float(solve_ph(np.array(0.0), np.array(0.0), [CYSTEINE], [np.array(0.1)]))
    # amphiprotic species: h^2 = K1 K2 C / (K1 + C) (Kw and K3 negligible here); the textbook
    # (pK1 + pK2)/2 is its dilute-acid limit and is 0.04 low at 0.1 M
    k1, k2 = 10**-1.71, 10**-8.33
    assert abs(ph - (-0.5 * np.log10(k1 * k2 * 0.1 / (k1 + 0.1)))) < 1e-3
    assert abs(ph - (1.71 + 8.33) / 2) < 0.05
    # titrating with three equivalents of NaOH removes every proton: strongly basic
    ph3 = float(solve_ph(np.array(0.3), np.array(0.0), [CYSTEINE], [np.array(0.1)]))
    assert ph3 > 11.5


def test_sodium_carbonate_by_hand() -> None:
    # 0.1 M Na2CO3: CO3^2- + H2O <-> HCO3- + OH-, Kb = Kw/Ka2; [OH-] ≈ sqrt(Kb C)
    kb = 1e-14 / 10**-10.33
    oh = (-kb + np.sqrt(kb * kb + 4 * kb * 0.1)) / 2
    ph = float(solve_ph(np.array(0.2), np.array(0.0), [CARBONATE], [np.array(0.1)]))
    assert abs(ph - (14 + np.log10(oh))) < 0.01


def test_fractions_sum_to_one_and_vectorise() -> None:
    h = 10.0 ** -np.linspace(0, 14, 50)
    f = CYSTEINE.fractions(h)
    assert f.shape == (50, 4) and np.allclose(f.sum(axis=1), 1.0)
    na = np.linspace(0, 0.3, 7)
    ph = solve_ph(na, np.zeros(7), [CYSTEINE], [np.full(7, 0.1)])
    assert np.all(np.diff(ph) > 0)  # more base, higher pH


def test_ionic_strength_by_hand() -> None:
    i = ionic_strength(np.array(7.0), [(np.array(0.1), 1), (np.array(0.1), -1)])
    assert abs(i - 0.1) < 1e-6  # water's own ions add 1e-7
    na2so4 = ionic_strength(np.array(7.0), [(np.array(0.2), 1), (np.array(0.1), -2)])
    assert abs(na2so4 - 0.3) < 1e-6
    # fully deprotonated carbonate at high pH: 0.2 M Na+ and 0.1 M CO3^2- -> 0.3 M
    hi = ionic_strength(np.array(13.0), [(np.array(0.2), 1)], [CARBONATE], [np.array(0.1)])
    assert abs(hi - (0.3 + 0.5 * 0.1)) < 0.01  # plus 0.1 M OH- at pH 13


def test_light_shares_by_beer_lambert() -> None:
    s = light_shares(np.array([[1.0], [0.5], [0.0]]))
    assert np.allclose(s[:, 0], [0.9, 1 - 10**-0.5, 0.0])
    two = light_shares(np.array([0.5, 0.5]))
    assert np.allclose(two, [0.45, 0.45])
    mixed = light_shares(np.array([2.0, 1.0, 0.0]))
    assert np.isclose(mixed.sum(), 0.999) and np.isclose(mixed[0] / mixed[1], 2.0)
