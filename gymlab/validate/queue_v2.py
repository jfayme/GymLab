"""Tonight's long runs for Shields model version 2, in order, with the checks between them (D-057).

    uv run python -m gymlab.validate.queue_v2                    # SBC, recovery, validation n50
    uv run python -m gymlab.validate.queue_v2 --learning-curve   # then n_cal 25 and 100

1. **SBC** of version 2's base model, 100 simulations at n_cal = 50 (5 workers, about 1–1.5 h),
   and its report, ``reports/phase1_sbc_v2.md``.
2. **SBC gate**: the queue stops here unless at least 85 of 100 fits pass every diagnostic and no
   parameter's ranks fail the uniformity test among the accepted fits, at a family-wise 1%
   (Bonferroni: χ² p < 0.01 / number of parameters). A per-parameter 1% over about 30
   parameters would stop a well-calibrated model about one night in four (1 − 0.99³⁰ ≈ 26%).
   Version 1's second SBC accepted 93 of 100 with none flagged even at 1% each. A failure goes
   to the failure protocol, as D-036 did, and validation is not started.
3. **Selection recovery** (``audit/selection_recovery.py``): 12 prior worlds with a planted clear
   cliff and the same 12 without, through the full selection (6 workers, about 1.5–2 h). It
   tells how to read version 2's gates; it does not gate the validation.
4. **Validation version 2 at n_cal = 50** (6 workers, about 14 h), after a row is appended to
   ``docs/validation_log.md`` with the commit, so the run is logged before any score is read. Its
   report goes to ``reports/phase1_validation_v2.md``.
5. With ``--learning-curve``: n_cal = 25 and 100 as well, in the same pool as step 4 (D-060).
   ``--workers`` sets the validation workers (6 by default; 14 from 27 November, D-060).

Every step is resumable: rerunning the queue skips finished work. Prior worlds and simulations
only until step 4; no validation score is read by the queue.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = "shields_direct_arylation"
SBC_N = 100
SBC_MIN_ACCEPTED = 85
LOG = ROOT / "docs" / "validation_log.md"


def _step(title: str) -> None:
    print(f"\n=== {dt.datetime.now():%Y-%m-%d %H:%M} {title}", flush=True)


def _run(*module_args: str) -> None:
    cmd = [sys.executable, "-m", *module_args]
    print("$ " + " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def sbc_verdict() -> tuple[bool, str]:
    from gymlab.calibrate.sbc import results_path
    from gymlab.calibrate.sbc_report import P_FLAG, summarise

    path = results_path(CONFIG, 50)
    records = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    accepted = [r for r in records if r["accepted"]]
    if len(accepted) < SBC_MIN_ACCEPTED:  # too few to test ranks, and below the gate anyway
        return False, f"{len(accepted)}/{len(records)} fits accepted (needs {SBC_MIN_ACCEPTED})"
    rows = summarise(accepted)
    limit = P_FLAG / len(rows)  # family-wise 1% over the parameters (Bonferroni)
    flagged = [r["parameter"] for r in rows if r["p_uniform"] < limit]
    ok = len(records) >= SBC_N and not flagged
    text = (f"{len(accepted)}/{len(records)} fits accepted; parameters with non-uniform ranks "
            f"among accepted (χ² p < {limit:.1e}): {', '.join(flagged) or 'none'}")  # fmt: skip
    return ok, text


def keep_awake() -> None:
    """Ask Windows not to sleep while this process runs (released when it exits)."""
    if sys.platform == "win32":
        import ctypes

        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)


def log_validation_start(sbc_text: str) -> None:
    """Append the run to the validation log before any score exists (Section 3.3)."""
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout.strip()  # fmt: skip
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                           check=True, capture_output=True, text=True).stdout.strip()  # fmt: skip
    priors = ROOT / "configs" / "priors" / f"{CONFIG}.yaml"
    sha = hashlib.sha256(priors.read_bytes()).hexdigest()[:12]
    marker = f"v2 (commit {commit}"
    if marker in LOG.read_text(encoding="utf-8"):
        return
    row = (
        f"| {dt.date.today():%Y-%m-%d} | {CONFIG} (catalysis) | {marker}"
        f"{', with uncommitted changes' if dirty else ''}; configuration version 2; priors "
        f"sha256 {sha}) | 100 calibration subsamples (validate/subsample.py, seed 20261125); "
        f"n_cal = 50 run first | **Started {dt.datetime.now():%Y-%m-%d %H:%M}; no score read "
        f"when this row was written.** SBC: {sbc_text} | Sign-free slopes and the threshold "
        f"operator set to infer, with gates from the activity-cliff screen (D-047, D-052, "
        f"D-053); universal prior predictive and lifecycle rules (D-051); quantities, "
        f"censoring and cuts from the configuration (D-056); failed fold fits refitted once, "
        f"candidate folds skipped when the base folds fail (D-052) |\n"
    )
    with LOG.open("a", encoding="utf-8") as f:
        f.write(row)
    print("logged:", row.strip()[:160], "...", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.validate.queue_v2")
    parser.add_argument("--learning-curve", action="store_true")
    parser.add_argument("--skip-recovery", action="store_true")
    parser.add_argument("--workers", type=int, default=6, help="validation workers (D-060)")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    keep_awake()

    _step("1. SBC of version 2 (100 simulations)")
    _run("gymlab.calibrate.sbc", "run", "--n", str(SBC_N), "--workers", "5", "--config", CONFIG)
    _run("gymlab.calibrate.sbc", "report")

    _step("2. SBC gate")
    ok, text = sbc_verdict()
    print(text, flush=True)
    if not ok:
        print("SBC did not pass: validation is not started. Read reports/phase1_sbc_v2.md; the "
              "failure protocol applies (as D-036).", flush=True)  # fmt: skip
        return 1

    if not args.skip_recovery:
        _step("3. Selection recovery of a planted gate (12 + 12 worlds)")
        _run("gymlab.audit.selection_recovery", "run", "--worlds", "12", "--workers", "6")
        _run("gymlab.audit.selection_recovery", "report")

    workers = str(args.workers)
    if args.learning_curve:  # one pool: n_cal = 50 is submitted first, the pool never drains
        _step("4–5. Validation version 2, all 100 subsamples (n_cal 50 first, then 25 and 100)")
        log_validation_start(text)
        _run("gymlab.validate.protocol", "run", "--version", "2", "--workers", workers)
    else:
        _step("4. Validation version 2, n_cal = 50")
        log_validation_start(text)
        _run("gymlab.validate.protocol", "run", "--version", "2", "--workers", workers,
             "--only", "n50")  # fmt: skip
    _run("gymlab.validate.protocol", "report", "--version", "2")
    _step("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
