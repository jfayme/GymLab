"""The gate-recovery study (D-053): it runs, is seeded, and reports its measures."""

from __future__ import annotations

from pathlib import Path

from gymlab.audit.gate_recovery import report, run, summary
from gymlab.config import load_config
from gymlab.worlds.design import DesignEncoder, synthetic_z_tables

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")
ENC = DesignEncoder(CFG, synthetic_z_tables(CFG, seed=5))


def test_gate_recovery_is_seeded_and_reports() -> None:
    a = run("shields_direct_arylation", 3, seed=11, permutations=40, encoder=ENC)
    b = run("shields_direct_arylation", 3, seed=11, permutations=40, encoder=ENC)
    assert [repr(t) for t in a] == [repr(t) for t in b] and len(a) == 3  # NaN-safe
    assert all(t.descriptor.startswith("ligand.") for t in a)  # 4-level components never
    assert all(0.0 <= t.visible <= 1.0 and t.width >= 0.1 for t in a)
    s = summary(a)
    assert set(s) >= {"power", "power_clear", "false_nomination", "by_visible", "by_width"}
    assert "Power by visibility" in report(a, "shields_direct_arylation", 11, 40)
