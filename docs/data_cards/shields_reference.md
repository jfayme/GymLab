# Data card: Shields reference trajectories (EDBO GP-EI and human game)

**Use:** reference curves for metric M9 on the dial-0 Shields world, and a human comparison on that world only (plan, R14 and Section 7). They are not used for fitting. Their extraction into `data/processed/reference_trajectories/` is P0.7.

**Source:** EDBO, commit `9b41eac3f6d9e520547702fd5b0c7ef6441625a4`, folder `experiments/`. Licence: MIT (repository). The paper says the tabulated game data are also at https://github.com/b-shields/EvML (Methods, "Data availability", PDF p. 10); GymLab uses the EDBO copy.

## Files in `data/raw/shields_reference/`

| File | SHA-256 | Shape | Content |
| --- | --- | --- | --- |
| `arylation_bo_results_GP-EI_bs=5.csv` | `d3658c04d1de56af1983373dcfd6f067e5a83de3847607c0696377edd0a6f57d` | 50 × 101 | An index column plus columns `0`–`99`: 50 rows (runs) by 100 experiments. No missing values. What each cell holds (the yield of that experiment, or the best so far) is resolved in P0.7 |
| `arylation_game_summary.csv` | `eea4985975ee25702bada5e595e878c3eebd720c58dcd5da94c7c344f08dab29` | 50 × 603 | One row per participant: `area`, `expertise`, `experience`, then `yield_i`, `temp_i`, `conc_i`, `solvent_i`, `ligand_i`, `base_i` for i = 1…100 |

## Participants (structure only)

- **Area:** Pharma 30, Academic 19, Other 1.
- **Expertise:** Process Chemist 15, Graduate Student 12, Engineer 11, Postdoc 6, Faculty 3, Med Chemist 3.
- **Experience:** 1–5 years 31, none 10, 5–10 years 6, over 10 years 3.
- **Experiments recorded per participant:** 10 to 100. The game's protocol (batch size, stopping rule) is to be confirmed from the paper's SI in P0.7.
