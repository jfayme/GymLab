# Validation log

Every validation run is appended here (EXECUTION_PLAN.md, Section 3.3): model version, data split, metrics, and what changed since the last run. More than five validation runs of the same world without a PI review triggers a STOP.

| Date | World | Model version | Data split | Metrics | Change since last run |
| --- | --- | --- | --- | --- | --- |
| 2026-11-26 | shields_direct_arylation (catalysis) | v1 (commit e7eaadf; priors configs/priors/shields_direct_arylation.yaml at c641f90) | 100 calibration subsamples (validate/subsample.py, seed 20261125): n_cal 50 × 30 random + 30 space-filling, n_cal 25 and 100 × 10 + 10; validation tier = all other grid points; test tier (extended set) untouched | **Partial, read 2026-11-26** (66 of 100 subsamples; the run was stopped to free the laptop; all 60 n_cal = 50 subsamples complete, learning curve 6 of 40, M9 and M10 not run). n_cal = 50, 48 accepted fits: M1 ρ 0.73, M2 0.41 (bootstrap CI 0.37–0.43: marginal), M3 81%, M4 13.0, M5 0.91, M6 0.90, M7 81% / 98%, M8 4 of 5 against both GPs (paired subsamples). **M1–M8 pass.** Caveats: 12 of 60 fits rejected (excluded; the GPs find those subsamples easier, so exclusion does not flatter the grey box); structure selection defaulted to base in 27 of 52 subsamples because the base model's fold fits failed their checks (D-044) | first validation run of this world |

