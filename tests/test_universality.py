"""Universality fixes (D-056): what the pipeline used to take from Shields' names and numbers it
now takes from each configuration, and Shields itself is unchanged."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gymlab.calibrate.model import model_spec
from gymlab.calibrate.priors import (
    detection_limit,
    load_priors,
    reaction_time_h,
    t2_amounts,
)
from gymlab.config import load_config
from gymlab.config.loader import read_yaml
from gymlab.config.schema import ChemistryConfig
from gymlab.worlds.design import DesignEncoder, candidate_pool, synthetic_z_tables

ROOT = Path(__file__).resolve().parents[1]
CHEM = ROOT / "configs" / "chemistry"
SHIELDS = load_config(CHEM / "shields_direct_arylation.yaml")
PRIORS = load_priors(SHIELDS.chemistry)
ENC = DesignEncoder(SHIELDS, synthetic_z_tables(SHIELDS, seed=4))


def _raw(name: str = "shields_direct_arylation") -> dict[str, Any]:
    return read_yaml(CHEM / f"{name}.yaml")


def test_quantities_are_declared_or_recognised_and_shields_is_unchanged() -> None:
    assert SHIELDS.factor_for("temperature") == "temperature"
    assert SHIELDS.factor_for("concentration") == "concentration"
    assert SHIELDS.factor_for("time") is None and SHIELDS.factor_for("loading") is None
    spec = model_spec(SHIELDS, ENC, PRIORS)
    assert spec.has_temperature and spec.t_ref_c == 105.0 and spec.c_ref == 0.1
    assert spec.t_rxn_h == 24.0 and spec.lod == 1.0
    assert (spec.y_low, spec.y_high, spec.censor_high) == (0.0, 100.0, 99.5)


def test_a_renamed_temperature_factor_must_say_what_it_is() -> None:
    raw = _raw()
    raw["factors"]["temp_c"] = raw["factors"].pop("temperature")
    raw["factors"]["temp_c"].pop("quantity")
    with pytest.raises(ValueError, match="must know what it is"):
        ChemistryConfig.model_validate(raw)
    raw["factors"]["temp_c"]["quantity"] = "temperature"
    cfg = ChemistryConfig.model_validate(raw)  # declared: the Arrhenius term is kept
    enc = DesignEncoder(cfg, synthetic_z_tables(cfg, seed=4))
    spec = model_spec(cfg, enc, PRIORS)
    assert spec.has_temperature and spec.t_ref_c == 105.0
    pool = candidate_pool(cfg)
    assert np.allclose(enc.encode(pool).temperature, pool["temp_c"].to_numpy(float))


def test_two_factors_cannot_be_the_same_quantity() -> None:
    raw = _raw()
    raw["factors"]["concentration"]["quantity"] = "temperature"
    with pytest.raises(ValueError, match="both the temperature"):
        ChemistryConfig.model_validate(raw)


def test_censoring_follows_the_configuration() -> None:
    raw = _raw()
    raw["measurement"]["censor_high"] = 98.0
    cfg = ChemistryConfig.model_validate(raw)
    assert model_spec(cfg, ENC, PRIORS).censor_high == 98.0
    raw["measurement"]["censor_high"] = 120.0
    with pytest.raises(ValueError, match="inside the measurement range"):
        ChemistryConfig.model_validate(raw)


def test_one_detection_limit_and_one_reaction_time() -> None:
    assert detection_limit(SHIELDS, PRIORS.raw) == 1.0
    assert reaction_time_h(SHIELDS, PRIORS.raw) == 24.0
    with pytest.raises(ValueError, match="detection limit"):
        detection_limit(SHIELDS, {**PRIORS.raw, "noise": {**PRIORS.raw["noise"], "lod": 0.5}})
    with pytest.raises(ValueError, match="reaction time"):
        reaction_time_h(SHIELDS, {**PRIORS.raw, "t_rxn_h": 12.0})


def test_t2_amounts_have_one_source_and_no_silent_default() -> None:
    a0, b_eq = t2_amounts(SHIELDS, PRIORS.raw)
    assert a0 is None and b_eq == 2.0  # imidazole_equiv; Shields gives no substrate_a_M
    from gymlab.kinetics.reduced import structured_yield

    with pytest.raises(ValueError, match="B equivalents"):
        structured_yield(np.ones(2), np.ones(2), np.ones(2), np, lambda x: x, template="T2")


def test_without_a_concentration_factor_the_ratio_is_one() -> None:
    cfg = load_config(CHEM / "toy_two_substrate.yaml")
    enc = DesignEncoder(cfg, synthetic_z_tables(cfg, seed=4))
    e = enc.encode(candidate_pool(cfg).iloc[:5])
    spec = model_spec(cfg, enc, load_priors(cfg.chemistry))
    assert np.allclose(e.concentration / spec.c_ref, 1.0)  # was 0.1 / 1.0 (D-056)


def test_priors_order_and_the_concentration_factor_must_agree() -> None:
    raw = dict(PRIORS.raw)
    raw["order"] = "none"
    from gymlab.calibrate.priors import PriorSpec

    with pytest.raises(ValueError, match="must agree"):
        model_spec(SHIELDS, ENC, PriorSpec(raw))


def test_cuts_are_shares_of_the_reported_range() -> None:
    from gymlab.calibrate.select import active_cut

    assert SHIELDS.measurement.fraction(0.10) == 10.0
    assert active_cut(SHIELDS, PRIORS) == 10.0
    raw = _raw()
    raw["measurement"]["range"] = [0.0, 1.0]  # a fraction instead of a percentage
    raw["measurement"]["censor_low"], raw["measurement"]["censor_high"] = 0.01, 0.995
    cfg = ChemistryConfig.model_validate(raw)
    assert cfg.measurement.fraction(0.10) == pytest.approx(0.1)
    her = load_config(CHEM / "her_photocatalysis.yaml")
    with pytest.raises(ValueError, match="no upper end"):
        her.measurement.fraction(0.10)


def test_factor_lists_and_alternative_descriptors_come_from_the_configuration() -> None:
    from gymlab.validate.protocol import factor_lists

    design, comps, conds = factor_lists()
    assert design == ["ligand", "base", "solvent", "concentration", "temperature"]
    assert comps == ["ligand", "base", "solvent"] and conds == ["concentration", "temperature"]
    assert SHIELDS.alternative_descriptors == {"ligand": ["vbur_min", "homo"],
                                               "solvent": ["dielectric"]}  # fmt: skip
    raw = _raw()
    raw["alternative_descriptors"] = {"temperature": ["x"]}
    with pytest.raises(ValueError, match="not a component"):
        ChemistryConfig.model_validate(raw)


def test_subsample_sizes_are_capped_by_the_data() -> None:
    from gymlab.validate.subsample import plan

    x = np.random.default_rng(0).normal(size=(90, 3))
    sizes = {s.n_cal for s in plan(90, x)}
    assert sizes == {25}  # 50 and 100 exceed half of 90 points
    assert {s.n_cal for s in plan(1728, np.random.default_rng(0).normal(size=(1728, 3)))} == {
        25, 50, 100}  # fmt: skip
