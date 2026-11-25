# Data card: Shields direct arylation grid

**Tier:** validation (all points outside a calibration subsample; plan, Section 6.6). Calibration subsamples are drawn from it in Phase 1.

**Source:** EDBO, commit `9b41eac3f6d9e520547702fd5b0c7ef6441625a4`, folder `experiments/data/direct_arylation/`. It is byte-identical to `examples/DOE/data/direct_arylation/` (checked file by file). Licence: MIT (repository). The paper names this repository as the home of the processed reaction data (Shields et al. 2021, Methods, "Data availability", PDF p. 10).

**Reference:** Shields, B. J. et al. *Nature* **590**, 89–96 (2021).

## Files in `data/raw/shields/`

| File | SHA-256 | Shape | Content |
| --- | --- | --- | --- |
| `experiment_index.csv` | `2e07b31fdc537098feb11cbf53dacdbaeffcb946b565144d77edaeb8d97bddfd` | 1,728 × 7 | `entry` (0–1727), `Base_SMILES`, `Ligand_SMILES`, `Solvent_SMILES`, `Concentration`, `Temp_C`, `yield` |
| `ligand-list.csv` | `ba82fa46bc6bd4057c47d4912b9d17ca55f03f9a3e29874137da27e10b7be6b0` | 12 × 5 | Ligand name, number in the paper, SMILES (free phosphine), atom-mapped SMILES |
| `base-list.csv` | `ade0201d62915b01898a57a5bca5450b3b43ebc640edebdf492d36ea3ed21835` | 4 × 11 | Base name, SMILES, anion, conjugate acid, cation |
| `solvent-list.csv` | `8b3220b20c33b47550cb56553db710553eed9a15eabafc23a83ecafc99b3e03e` | 4 × 2 | Solvent name, SMILES |
| `ligand-boltzmann_dft.csv` | `d3faa322224601f438743ca13dc97c88e7648de7976ffb9539363b4db974ab8b` | 12 × 1,832 | EDBO (auto-qchem) Boltzmann-averaged DFT descriptors: the fallback ligand descriptors (plan, Section 4.1) |
| `base_dft.csv` | `a8102cbe2120a4bfd8ffdbc38d430f8b3bdac9296d741e498f17bb4ac2423c07` | 4 × 322 | EDBO DFT descriptors of the bases |
| `solvent_dft.csv` | `e07a83d3f6fe32a289d9abf824aa5cf66fda4b8938da4920af82f5826dab5163` | 4 × 139 | EDBO DFT descriptors of the solvents |

## Design

12 ligands × 4 bases × 4 solvents × 3 concentrations × 3 temperatures = 1,728. The data file has 12, 4, 4, 3 and 3 distinct values for these columns. Completeness and duplicates are checked in the data audit (P0.6).

- **Ligands** (EDBO names): BrettPhos, PPhtBu2, tBPh-CPhos, PCy3 HBF4, PPh3, X-Phos, P(fur)3, PPh2Me, GorlosPhos HBF4, JackiePhos, CgMe-PPh, PPhMe2. The two HBF4 salts are given as free-phosphine SMILES.
- **Bases:** KOAc, KOPiv, CsOAc, CsOPiv (a 2 × 2 of anion and cation).
- **Solvents:** BuOAc, p-xylene, BuCN, DMAc.
- **Concentration:** 0.057, 0.1, 0.153 (M; unit and what it refers to: P0.3).
- **Temperature:** 90, 105, 120 °C.

## Fixed conditions and units

To be resolved in P0.3 from the paper and its SI, with page references: reaction time, catalyst (Pd source and loading), ligand loading, substrate identities and ratio, the limiting reagent, what `Concentration` refers to, and the yield's analytical method. The paper's Methods mention ¹⁹F NMR yields against 1-fluoronaphthalene (PDF p. 10; to be confirmed for this reaction in P0.3).

## Known issues

- 494 of 1,728 yields are exactly zero (plan, R5; recount in P0.6).
- No replicates (plan, R6).
- The data are public and widely studied, so the dial-0 Shields world is a development and validation world only (plan, R4).
