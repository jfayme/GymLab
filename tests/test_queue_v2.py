"""Tonight's queue (D-057): the SBC gate and the validation-log entry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gymlab.validate.queue_v2 as q


def _write_sbc(path: Path, n: int, accepted: int) -> None:
    rows = []
    for i in range(n):
        rows.append({"i": i, "accepted": i < accepted, "diagnostics": {},
                     "ranks": {}, "truth": {}})  # fmt: skip
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_the_sbc_gate_needs_enough_accepted_fits(monkeypatch: Any, tmp_path: Path) -> None:
    import gymlab.calibrate.sbc as sbc
    import gymlab.calibrate.sbc_report as rep

    path = tmp_path / "sbc.jsonl"
    monkeypatch.setattr(sbc, "results_path", lambda config, n_cal: path)
    monkeypatch.setattr(rep, "summarise", lambda records: [{"parameter": "a", "p_uniform": 0.5}])
    _write_sbc(path, 100, 93)
    ok, text = q.sbc_verdict()
    assert ok and "93/100" in text
    _write_sbc(path, 100, 80)
    assert not q.sbc_verdict()[0]
    _write_sbc(path, 100, 95)
    rows = [{"parameter": f"p{i}", "p_uniform": 0.5} for i in range(30)]
    rows[0]["p_uniform"] = 0.005  # below 1% for one parameter, but not family-wise
    monkeypatch.setattr(rep, "summarise", lambda records: rows)
    assert q.sbc_verdict()[0]
    rows[0]["p_uniform"] = 1e-5  # below 1% / 30: a real failure
    ok, text = q.sbc_verdict()
    assert not ok and "p0" in text
    _write_sbc(path, 100, 0)
    assert not q.sbc_verdict()[0]  # no accepted fits: a clean refusal, not a crash


def test_the_validation_start_is_logged_once(monkeypatch: Any, tmp_path: Path) -> None:
    log = tmp_path / "validation_log.md"
    log.write_text("| Date | World |\n", encoding="utf-8")
    monkeypatch.setattr(q, "LOG", log)
    q.log_validation_start("93/100 fits accepted")
    q.log_validation_start("93/100 fits accepted")
    text = log.read_text(encoding="utf-8")
    assert text.count("v2 (commit") == 1 and "no score read" in text
