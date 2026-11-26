# Validation log

Every validation run is appended here (EXECUTION_PLAN.md, Section 3.3): model version, data split, metrics, and what changed since the last run. More than five validation runs of the same world without a PI review triggers a STOP.

| Date | World | Model version | Data split | Metrics | Change since last run |
| --- | --- | --- | --- | --- | --- |
| 2026-11-26 | shields_direct_arylation (catalysis) | v1 (commit e7eaadf; priors configs/priors/shields_direct_arylation.yaml at c641f90) | 100 calibration subsamples (validate/subsample.py, seed 20261125): n_cal 50 × 30 random + 30 space-filling, n_cal 25 and 100 × 10 + 10; validation tier = all other grid points; test tier (extended set) untouched | running: results in reports/phase1_validation.md when complete | first validation run of this world |

