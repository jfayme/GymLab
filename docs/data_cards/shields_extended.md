# Data card: Shields extended set (two new ligands)

**Tier:** test. It is used **once**, at the end of Phase 1 (P1.9), to measure ligand extrapolation (plan, Sections 6.6 and 7). No model, prior, descriptor choice or structure choice may see its yields. Phase 0 records its structure only: no yield statistics are computed on it (docs/decisions.md, D-017).

**Source:** EDBO, commit `9b41eac3f6d9e520547702fd5b0c7ef6441625a4`, folder `experiments/data/direct_arylation_extended/`. Licence: MIT (repository).

## Files in `data/raw/shields_extended/`

| File | SHA-256 | Shape | Content |
| --- | --- | --- | --- |
| `experiment_index.csv` | `58513d74b0e2e266b498895cdc3f185a08566af597249d8f02c538dff454c402` | 256 × 7 | Same columns as the main grid; `entry` runs 1728–1983 |
| `ligand-boltzmann_dft.csv` | `c9d495f18fddc356d454e2a31ffa56faeb307e3a55f04bde03d244bd117b5aec` | 2 × 967 | EDBO DFT descriptors of the two new ligands |

## Design

Two new ligands, 128 runs each:
- `P(C1=CC=CC=C1)(C2CCCCC2)C3=CC=CC=C3`, PPh₂Cy (kraken DFT ID 162);
- `C1(P(C2CCCCC2)C3CCCCC3)=CC=CC=C1C4=CC=CC=C4`, CyJohnPhos (kraken DFT ID 5).

The 4 bases × 4 solvents × 3 concentrations × 3 temperatures would give 144 runs per ligand, so these 128 cover part of that grid. Which combinations are present is a structural check for P0.6. The paper names them P(Ph)₂Cy and Cy-JohnPhos (Shields et al. SI p. 70, Fig. S45: "We selected P(Ph)2Cy and Cy-JohnPhos as ligands to include in the test set"). The same reaction conditions apply as for the main grid ([shields](shields.md)).

## Known issues

- The EDBO ligand DFT table for this set has 967 columns, against 1,832 for the main set, so EDBO's own descriptors are not directly comparable between the two sets. This is one more reason to prefer kraken, which covers both ligands.
