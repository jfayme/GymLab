# Data card: Burger et al. 2020 Supplementary Data

**Use:** a reference for resolving the HypBO units and the "SC" subset (P0.3). It is not fitted.

**Source:** supplied by the PI as `external/papers/41586_2020_2442_MOESM2_ESM.csv`, the Supplementary Data file of Burger, B. et al. A mobile robotic chemist. *Nature* **583**, 237–241 (2020), https://doi.org/10.1038/s41586-020-2442-2. Terms: no licence statement found in the paper or the file. The article is "© The Author(s), under exclusive licence to Springer Nature Limited 2020" (PDF p. 5).

## File in `data/raw/burger2020/`

| File | SHA-256 | Shape |
| --- | --- | --- |
| `41586_2020_2442_MOESM2_ESM.csv` | `0beeaa80b1dbc369377d99b46858ffb835fdb540d7dd4c32e5bd6b2059b4215b` | 595 × 24 |

## Columns

- `hydrogen_evolution_micromol` and `oxygen_evolution_micromol`.
- For each of the 11 dispensed components (P10 and ten liquids, water included), `<component>_to_dispense` (the target) and `<component>_dispensed` (the measured amount). The components are P10-MIX1, water, NaCl-3M, PVP-1wt, SDS-1wt, Sodiumsilicate-1wt, AcidRed871_0gL, RhodamineB1_0gL, MethyleneB_250mgL, NaOH-1M and L-Cysteine-100gL.

Its component names match HypBO's BB spelling, and it adds a water column.

## Resolved in P0.3

- **Units:** `_to_dispense` and `_dispensed` are mL of stock solution for the liquids (water included) and mg for P10 (article Fig. 4 legend, PDF p. 4). Every row's target liquid volumes add up to exactly 5.00 mL; the measured volumes add up to 4.905–5.095 mL. Targets are on the 0.25 mL and 0.2 mg grids (PDF p. 3).
- **H₂:** `hydrogen_evolution_micromol` is µmol of H₂ after the 60 min photolysis (Extended Data Fig. 6 legend, PDF p. 13).
- **Relation to HypBO BB:** 581 of the 595 rows equal BB rows exactly, matching HypBO's values to the `_dispensed` columns and its `Target` to `hydrogen_evolution_micromol`. BB adds batch 1 (16 rows) and the baseline controls (80 more rows), which this file leaves out. The file's last 14 rows (indices 581–594) match no BB row; this is an open question ([hypbo_her](hypbo_her.md)).
