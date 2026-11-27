"""The after-queue (D-058): it reads version 2's verdict and queue_v2's end correctly."""

from __future__ import annotations

import os
from pathlib import Path

import gymlab.validate.queue_after as qa


def test_verdict_is_read_from_the_report(tmp_path: Path) -> None:
    rep = tmp_path / "r.md"
    assert qa.verdict(rep) is None
    rep.write_text("x\nPass levels M1–M8 for version 2: **PASS**\n", encoding="utf-8")
    assert qa.verdict(rep) is True
    rep.write_text("Pass levels M1–M8 for version 2: **FAIL**", encoding="utf-8")
    assert qa.verdict(rep) is False


def test_queue_end_and_process_checks(tmp_path: Path) -> None:
    log = tmp_path / "q.log"
    log.write_text("=== 2026-11-27 00:12 3. Selection recovery\n", encoding="utf-8")
    assert not qa.queue_done(log)
    log.write_text(log.read_text("utf-8") + "=== 2026-11-27 15:40 done\n", encoding="utf-8")
    assert qa.queue_done(log)
    assert qa.alive(os.getpid()) and not qa.alive(999_999)
