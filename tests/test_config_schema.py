"""Configuration schema (P0.1): the three configurations validate; bad ones are rejected."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from gymlab.cli import main
from gymlab.config import ChemistryConfig, config_hash, load_config
from gymlab.config.loader import read_yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs" / "chemistry").glob("*.yaml"))
SHIELDS = ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml"


@pytest.fixture
def shields_raw() -> dict[str, Any]:
    raw = read_yaml(SHIELDS)
    assert isinstance(raw, dict)
    return copy.deepcopy(raw)


def _validate(raw: dict[str, Any]) -> ChemistryConfig:
    return ChemistryConfig.model_validate(raw)


def test_three_configurations_exist() -> None:
    names = {p.stem for p in CONFIGS}
    assert {"shields_direct_arylation", "her_photocatalysis", "toy_two_substrate"} <= names


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_configuration_validates(path: Path) -> None:
    config = load_config(path)
    assert config.chemistry == path.stem


def test_on_and_off_stay_strings() -> None:
    config = load_config(SHIELDS)
    assert config.operators["threshold"].mode == "infer"  # model versions 2 and 3 (D-052, D-075)
    assert config.operators["threshold"].on == "selected"  # the base fit's descriptors (D-078)
    assert config.literature_gate is not None and config.literature_gate.mode == "on"
    assert config.literature_gate.on == "ligand.vbur_vbur_min"  # kraken's, catalogue v1 (D-076)
    assert config.modules.activation.mode == "off"


def test_shields_version_3_keeps_its_literature_knowledge_unused() -> None:
    config = load_config(SHIELDS)
    assert config.version == 3 and config.catalogue == "v1"
    assert config.signs == {} and len(config.literature_signs) == 4
    lit = config.with_literature()
    assert lit.operators["threshold"].on == "ligand.vbur_vbur_min" and len(lit.signs) == 4
    assert config.factors["ligand"].catalyst and not config.factors["base"].catalyst


def test_more_than_three_descriptors_only_as_horseshoe_candidates(shields_raw: dict) -> None:
    """D-075, change 6: the ligand's 20 representatives are candidates under the horseshoe; they
    count neither against three per component nor against six in total."""
    config = _validate(shields_raw)
    assert config.factors["ligand"].selection == "horseshoe"
    assert len(config.factors["ligand"].descriptors or []) == 20
    assert config.factors["solvent"].descriptors == ["dielectric", "hba"]
    shields_raw["factors"]["ligand"]["selection"] = "none"
    with pytest.raises(ValidationError, match="at most three"):
        _validate(shields_raw)


def test_only_components_can_be_part_of_the_catalyst(shields_raw: dict) -> None:
    from gymlab.config.schema import ChemistryConfig

    shields_raw["factors"]["temperature"]["catalyst"] = True
    with pytest.raises(ValueError, match="only a component"):
        ChemistryConfig.model_validate(shields_raw)


def test_true_and_false_are_still_booleans(tmp_path: Path) -> None:
    path = tmp_path / "x.yaml"
    path.write_text("a: true\nb: off\nc: yes\n", encoding="utf-8")
    assert read_yaml(path) == {"a": True, "b": "off", "c": "yes"}


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update(unknown_key=1),
        lambda r: r["factors"]["ligand"].update(colour="blue"),
        lambda r: r["operators"].update(volcano={"mode": "on"}),
        lambda r: r["operators"]["threshold"].update(strength=2.0),
        lambda r: r["card"].update(seed_data=True),
        lambda r: r["modules"].update(teleport="on"),
    ],
    ids=["top", "factor", "operator-name", "operator-field", "card", "module"],
)
def test_unknown_keys_rejected(shields_raw: dict[str, Any], mutate: Any) -> None:
    mutate(shields_raw)
    with pytest.raises(ValidationError):
        _validate(shields_raw)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: r["operators"]["threshold"].update(on="ligand.cone_angle"), "no descriptor"),
        (lambda r: r["operators"]["threshold"].update(on="ligand"), "attach to a descriptor"),
        (lambda r: r["operators"]["threshold"].update(target="teleport"), "not a process"),
        (
            lambda r: r["operators"]["pairwise_matching"].update(pairs=[["ligand", "colour"]]),
            "unknown factor",
        ),
        (
            lambda r: r["modules"].update(off_cycle={"mode": "infer", "component": "acid"}),
            "unknown factor",
        ),
        (
            lambda r: r["signs"].update(
                {"cat:ligand.vbur_vbur_min": {"sign": "+", "reason": "short"}}
            ),
            "at least 10",
        ),
        (
            lambda r: r["signs"].update(
                {"fly:ligand.vbur_vbur_min": {"sign": "+", "reason": "x" * 20}}
            ),
            "signs key",
        ),
        (lambda r: r["card"].update(objective="maximise_selectivity"), "not among the observables"),
        (lambda r: r["card"].update(objective="improve_yield"), "objective must be"),
        (lambda r: r["card"].update(batch_size=100), "exceeds budget"),
        (lambda r: r["fixed"].update(time_h={"value": 12.0, "unit": "h"}), "needs a source"),
        (
            lambda r: r["factors"]["solvent"].update(descriptors=["a", "b", "c", "d"]),
            "at most three",  # the solvent has no horseshoe (D-075)
        ),
        (lambda r: r["factors"]["concentration"].update(levels=3), "numeric levels"),
        (lambda r: r["factors"]["ligand"].update(levels=[1, 2, 3]), "names, not numbers"),
        (lambda r: r["factors"]["concentration"].update(descriptors=["x"]), "components only"),
        (lambda r: r.update(template="T9"), "T1"),
    ],
)
def test_bad_references_rejected(shields_raw: dict[str, Any], mutate: Any, message: str) -> None:
    mutate(shields_raw)
    with pytest.raises(ValidationError, match=message):
        _validate(shields_raw)


def test_at_most_six_descriptors_in_total(shields_raw: dict[str, Any]) -> None:
    # three fixed ligand descriptors, outside the horseshoe, plus two each for base and solvent
    shields_raw["factors"]["ligand"]["descriptors"] = ["vbur_vbur_min", "homo", "cone_angle"]
    shields_raw["factors"]["ligand"]["selection"] = "none"
    with pytest.raises(ValidationError, match="six descriptors"):
        _validate(shields_raw)


def test_fixed_value_with_source_accepted(shields_raw: dict[str, Any]) -> None:
    shields_raw["fixed"]["time_h"] = {"value": 12.0, "unit": "h", "source": "paper, p. 3"}
    assert _validate(shields_raw).fixed["time_h"].value == 12.0


def test_hash_ignores_key_order_and_comments(shields_raw: dict[str, Any], tmp_path: Path) -> None:
    reordered = dict(reversed(list(shields_raw.items())))
    path = tmp_path / "reordered.yaml"
    path.write_text("# a comment\n" + yaml.safe_dump(reordered, sort_keys=False), encoding="utf-8")
    assert config_hash(load_config(path)) == config_hash(load_config(SHIELDS))


def test_hash_changes_with_any_value(shields_raw: dict[str, Any]) -> None:
    base = config_hash(_validate(shields_raw))
    shields_raw["card"]["budget"] = 51
    assert config_hash(_validate(shields_raw)) != base


def test_cli_validate_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate-config", *map(str, CONFIGS)]) == 0
    assert capsys.readouterr().out.count("ok ") == len(CONFIGS)
    bad = tmp_path / "bad.yaml"
    bad.write_text("chemistry: Bad Name\n", encoding="utf-8")
    assert main(["validate-config", str(bad)]) == 1


@pytest.mark.parametrize("name", ["shields_direct_arylation", "her_photocatalysis"])
def test_real_chemistries_have_resolved_sourced_facts(name: str) -> None:
    """P0.3 acceptance: every fixed value has a source; every amount or condition has a unit."""
    config = load_config(ROOT / "configs" / "chemistry" / f"{name}.yaml")
    unresolved = [k for k, v in config.fixed.items() if v.value is None or not v.source]
    assert not unresolved, f"fixed values without a value or source: {unresolved}"
    no_unit = [k for k, f in config.factors.items() if f.role != "component" and not f.unit]
    assert not no_unit, f"factors without a unit: {no_unit}"
    assert config.measurement.unit
