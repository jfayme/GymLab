"""The selection-recovery study (D-057): worlds, arms and records, with selection stubbed."""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any

import pytest

import gymlab.audit.selection_recovery as sr
from gymlab.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")


def test_gate_only_switches_off_every_other_candidate() -> None:
    from gymlab.calibrate.model import model_spec
    from gymlab.calibrate.priors import load_priors
    from gymlab.calibrate.select import candidates
    from gymlab.worlds.design import DesignEncoder, synthetic_z_tables

    cfg = sr.gate_only(CFG)
    enc = DesignEncoder(cfg, synthetic_z_tables(cfg, seed=1))
    assert candidates(cfg, model_spec(cfg, enc, load_priors(cfg.chemistry)),
                      load_priors(cfg.chemistry)) == []  # fmt: skip
    assert cfg.operators["threshold"].mode == "infer"  # the gates stay


def test_records_have_both_arms_and_the_planted_gate(monkeypatch: Any, tmp_path: Path) -> None:
    import gymlab.calibrate.select as sel

    def fake_select(cfg: Any, spec: Any, priors: Any, guard: Any, rows: list[int], enc: Any,
                    y: Any, seed: int, **kw: Any) -> Any:  # fmt: skip
        guard.check_fit_rows(rows)
        assert len(rows) == len(y) == enc.z.shape[0] <= sr.N_CAL
        diag = types.SimpleNamespace(accepted=True)
        return types.SimpleNamespace(spec=spec, diagnostics=diag, comparisons=[], method="loo")

    monkeypatch.setattr(sel, "select", fake_select)
    a = sr.run_world(0, "gated", "shields_direct_arylation", 5, False)
    b = sr.run_world(0, "null", "shields_direct_arylation", 5, False)
    assert a["planted"] == b["planted"]  # the same world and gate in both arms
    assert a["planted"]["width"] < sr.CLEAR_WIDTH and a["planted"]["visible"] >= sr.CLEAR_VISIBLE
    v = int(CFG.version)  # the configuration's model version (3 since D-077)
    assert not a["kept_planted"] and a["version"] == v == 3
    monkeypatch.setattr(sr, "OUT", tmp_path)
    (tmp_path / f"shields_direct_arylation_v{v}.jsonl").write_text(
        json.dumps(a) + "\n" + json.dumps(b) + "\n", encoding="utf-8"
    )
    monkeypatch.setattr(sr, "ROOT", tmp_path)
    (tmp_path / "reports").mkdir()
    text = sr.report("shields_direct_arylation", v)
    assert "The elpd rule kept it" in text and "0%" in text


@pytest.mark.parametrize("arm", ["gated", "null"])
def test_summary_counts(arm: str) -> None:
    rec = {"world": 0, "arm": arm, "planted": {"descriptor": "ligand.vmin", "sign": 1.0},
           "nominated": ["gate:ligand.vmin+"], "kept_gates": [("ligand.vmin", 1.0)],
           "kept_planted": True, "base_accepted": True, "method": "kfold", "seconds": 60.0,
           "comparisons": [{"candidate": "gate:ligand.vmin+", "delta": 6.0}]}  # fmt: skip
    s = sr.summary([rec])
    if arm == "gated":
        assert s["kept"] == 1.0 and s["nominated"] == 1.0 and s["delta_median"] == 6.0
        assert s["kept_if_nominated"] == 1.0 and s["n_screened"] == 1
        # a world whose base fit failed was never screened: not counted as a miss
        failed = {**rec, "world": 1, "base_accepted": False, "nominated": [],
                  "kept_gates": [], "kept_planted": False, "comparisons": []}  # fmt: skip
        s = sr.summary([rec, failed])
        assert s["nominated"] == 1.0 and s["n_screened"] == 1 and s["kept"] == 0.5
    else:
        assert s["false_kept"] == 1.0


def test_wilson_interval_and_skipped_worlds() -> None:
    lo, hi = sr.wilson(6, 12)
    assert 0.2 < lo < 0.3 and 0.7 < hi < 0.8
    assert sr.wilson(0, 10)[0] == 0.0 and sr.wilson(10, 10)[1] == 1.0  # no "-0%" in the report
    skipped = {"world": 1, "arm": "gated", "skipped": "no clear cliff", "seconds": 0.0}
    s = sr.summary([skipped])
    assert s["skipped"] == 1 and s["n_gated"] == 0
    # the progress line of a skipped world (a KeyError here stopped the run of 27 November)
    assert sr.describe(skipped) == "world 1 gated: skipped (no clear cliff) (0 s)"
    fitted = {"world": 0, "arm": "null", "kept_gates": [], "seconds": 79.4}
    assert sr.describe(fitted) == "world 0 null: kept [] (79 s)"
