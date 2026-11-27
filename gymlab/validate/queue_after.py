"""The other runs that check the current code and architecture (D-058).

    uv run python -m gymlab.validate.queue_after a                     # now, beside queue_v2
    uv run python -m gymlab.validate.queue_after b --after-pid <pid>   # when queue_v2 ends

**Part a** does not depend on tonight's validation. It runs one process at a time beside
``queue_v2``, which leaves most of the machine idle:

1. the Reizman case i prior predictive check (P1.12's prerequisite, never run; D-051 criteria);
2. if it passes, P1.12, the lifecycle-module comparison on Reizman case i. It exercises time
   and loading as declared quantities (D-056) and the lifecycle modules, and reads no
   validation score: the whole case is its calibration tier;
3. the toy prior predictive under the D-051 criteria (its report predates them);
4. the formulation fit smoke: one calibration subsample, with and without pairwise terms,
   diagnostics and times only, no validation score. The first real fit of the
   configuration-driven T6 model (D-056).

**Part b** needs version 2's validation records, so it waits for ``queue_v2`` to finish:

5. stop unless ``queue_v2`` reported "done";
6. if version 2 passes M1–M8: P1.8 (the reference fit on all 1,728 points and the eight
   sensitivity variants on 20 subsamples, with ``literature`` in place of ``unsigned``), then
   M9 and M10, and the version 2 report again with them. The sensitivity run is logged in
   ``docs/validation_log.md`` first. If version 2 fails, they are skipped: they belong to a
   validated model;
7. the learning curve, n_cal = 25 and 100.

Not run, on purpose:

- the toy SBC (about 18 h per fit; the option is the PI's);
- P1.11 (the data set is the PI's choice);
- P1.9 (once, on the final model, after the PI's verdict);
- the formulation validation (D-041 to D-043 await the PI's review, recommended before any
  formulation score is read).
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUEUE_LOG = ROOT / "data" / "processed" / "queue_v2.log"
REPORT_V2 = ROOT / "reports" / "phase1_validation_v2.md"
LOG = ROOT / "docs" / "validation_log.md"


def _step(title: str) -> None:
    print(f"\n=== {dt.datetime.now():%Y-%m-%d %H:%M} {title}", flush=True)


def _run(*module_args: str, check: bool = True) -> int:
    cmd = [sys.executable, "-m", *module_args]
    print("$ " + " ".join(cmd[1:]), flush=True)
    return subprocess.run(cmd, cwd=ROOT, check=check).returncode


def part_a() -> int:
    _step("1. Reizman case i prior predictive (D-051)")
    pp = _run("gymlab.calibrate.prior_predictive", "--config", "reizman_suzuki_i", check=False)
    if pp == 0:
        _step("2. P1.12: lifecycle modules on Reizman case i")
        _run("gymlab.validate.lifecycle", "--config", "reizman_suzuki_i", check=False)
    else:
        print("Reizman prior predictive failed: P1.12 not fitted (reports/"
              "phase1_prior_predictive_reizman_suzuki_i.md)", flush=True)  # fmt: skip
    _step("3. Toy prior predictive (D-051 criteria)")
    _run("gymlab.calibrate.prior_predictive", "--config", "toy_two_substrate", check=False)
    _step("4. Formulation fit smoke (T6 from the configuration, D-056)")
    _run("gymlab.validate.formulation_protocol", "smoke", "--version", "1", check=False)
    _step("part a done")
    return 0


def alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True)
    return str(pid) in out.stdout


def queue_done(log: Path = QUEUE_LOG) -> bool:
    return log.exists() and re.search(r"^=== .* done$", log.read_text("utf-8"), re.M) is not None


def verdict(report: Path = REPORT_V2) -> bool | None:
    """Version 2's M1–M8 verdict from its report (None if absent)."""
    if not report.exists():
        return None
    m = re.search(
        r"Pass levels M1–M8 for version 2: \*\*(PASS|FAIL)\*\*", report.read_text("utf-8")
    )
    return None if m is None else m.group(1) == "PASS"


def log_sensitivity_start() -> None:
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout.strip()  # fmt: skip
    marker = f"v2 sensitivity (P1.8; commit {commit}"
    if marker in LOG.read_text(encoding="utf-8"):
        return
    row = (
        f"| {dt.date.today():%Y-%m-%d} | shields_direct_arylation (catalysis) | {marker}) | "
        f"the first 10 random and 10 space-filling n_cal = 50 subsamples of version 2 | "
        f"**Started {dt.datetime.now():%Y-%m-%d %H:%M}; no score read when this row was "
        f"written.** Eight variants: noise ×½ and ×2, gate off, literature (version 1's "
        f"signs and gate), LOD ½ and 2, alternative descriptors, template T2 | Run after "
        f"version 2 passed M1–M8 (D-058) |\n"
    )
    with LOG.open("a", encoding="utf-8") as f:
        f.write(row)


def part_b(after_pid: int | None, workers: int = 8, queue_log: Path = QUEUE_LOG) -> int:
    _step("5. Waiting for queue_v2")
    while after_pid is not None and alive(after_pid):
        time.sleep(60)
    if not queue_done(queue_log):
        print(f"queue_v2 did not finish ('done' missing in {queue_log.name}): part b stops.",
              flush=True)  # fmt: skip
        return 1
    v = verdict()
    print(f"version 2 M1–M8 verdict: {v}", flush=True)
    w = str(workers)
    if v:
        _step("6. P1.8, M9 and M10 on version 2")
        log_sensitivity_start()
        _run("gymlab.validate.sensitivity", "reference", "--version", "2")
        _run("gymlab.validate.sensitivity", "run", "--version", "2", "--workers", w)
        _run("gymlab.validate.sensitivity", "report", "--version", "2")
        _run("gymlab.validate.m9", "--version", "2", "--workers", w)
        _run("gymlab.viz.fingerprint", "--version", "2")
        _run("gymlab.validate.protocol", "report", "--version", "2")
    else:
        print("version 2 did not pass (or has no report): P1.8, M9 and M10 skipped.", flush=True)
    _step("7. Learning curve of version 2 (n_cal 25 and 100; skips subsamples already run)")
    for prefix in ("n25", "n100"):
        _run("gymlab.validate.protocol", "run", "--version", "2", "--workers", w,
             "--only", prefix)  # fmt: skip
    _run("gymlab.validate.protocol", "report", "--version", "2")
    _step("part b done")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.validate.queue_after")
    parser.add_argument("part", choices=("a", "b"))
    parser.add_argument("--after-pid", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8, help="part b's workers (D-060)")
    parser.add_argument("--queue-log", type=Path, default=QUEUE_LOG,
                        help="queue_v2's log, read for its 'done' line")  # fmt: skip
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    from gymlab.validate.queue_v2 import keep_awake

    keep_awake()
    if args.part == "a":
        return part_a()
    return part_b(args.after_pid, args.workers, args.queue_log)


if __name__ == "__main__":
    raise SystemExit(main())
