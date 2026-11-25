# Data card: Burger et al. 2020 Supplementary Data

**Use:** a reference for resolving the HypBO units and the "SC" subset (P0.3). It is not fitted.

**Source:** supplied by the PI as `external/papers/41586_2020_2442_MOESM2_ESM.csv`, the Supplementary Data file of Burger, B. et al. A mobile robotic chemist. *Nature* **583**, 237–241 (2020), https://doi.org/10.1038/s41586-020-2442-2. Terms: no licence statement found in the paper or the file. The article is "© The Author(s), under exclusive licence to Springer Nature Limited 2020" (PDF p. 5).

## File in `data/raw/burger2020/`

| File | SHA-256 | Shape |
| --- | --- | --- |
| `41586_2020_2442_MOESM2_ESM.csv` | `0beeaa80b1dbc369377d99b46858ffb835fdb540d7dd4c32e5bd6b2059b4215b` | 595 × 24 |

## Columns

- `hydrogen_evolution_micromol` and `oxygen_evolution_micromol`.
- For each of the 11 dispensed liquids, `<component>_to_dispense` (the target) and `<component>_dispensed` (the measured amount). The components are P10-MIX1, water, NaCl-3M, PVP-1wt, SDS-1wt, Sodiumsilicate-1wt, AcidRed871_0gL, RhodamineB1_0gL, MethyleneB_250mgL, NaOH-1M and L-Cysteine-100gL.

Its component names match HypBO's BB spelling, and it adds a water column. The first rows agree with HypBO's BB values on some components (P10, Acid Red 87, rhodamine B) but not on others (NaCl, PVP, L-cysteine). The full row-by-row comparison is P0.3.

## To resolve in P0.3

- The units of `_to_dispense` and `_dispensed` (mL of stock solution? and P10 as a dispersion?), from the paper's Methods and SI.
- Why the file has 595 rows against 677 in HypBO's BB file.
