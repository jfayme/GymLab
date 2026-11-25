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
- **Concentration:** 0.057, 0.1, 0.153 M of the limiting aryl bromide (derived; see below).
- **Temperature:** 90, 105, 120 °C.

## Fixed conditions and units (P0.3)

The reaction is reaction 3 of the paper: Pd-catalysed direct arylation of 1-methyl-1H-imidazole-4-carbonitrile with 1-bromo-2-fluorobenzene, giving 5-(2-fluorophenyl)-1-methyl-1H-imidazole-4-carbonitrile. It is a step in the commercial synthesis of BMS-911543 (SI p. 57). "SI p." is the printed page of the Shields SI (PDF page = SI page + 1). "PDF p." is a page of the article PDF.

| Fact | Value | Source |
| --- | --- | --- |
| Reaction time | 24 h | SI p. 61, Reaction Execution: "stirred at the desired temperature (90, 105 or 120 °C) for 24 h" |
| Limiting reagent | 1-bromo-2-fluorobenzene, 0.02 mmol per well | SI p. 60. The paper's mol% and equivalents are relative to it: 0.45 µmol dimer / 20 µmol = 2.25 mol%; 1.0 µmol ligand / 20 µmol = 5 mol% |
| Precatalyst and loading | [Pd(allyl)Cl]₂, 2.25 mol% (dimer) = **4.5 mol% Pd** | Article Fig. 4a, PDF p. 6; SI p. 60 (0.45 µmol dimer per well); the single-precatalyst choice is on SI p. 58 |
| Ligand loading | 5 mol% (1.0 µmol per well); L : Pd ≈ 1.1 | Article Fig. 4a, PDF p. 6; SI p. 60 (100 µL of a 25 µmol / 2.5 mL solution). The HBF₄ salts are weighed as salts; the base frees the phosphine |
| Base | 3 equiv. (0.045 mmol per well) | Article Fig. 4a, PDF p. 6; SI p. 60 |
| Imidazole | **2 equiv.** (derived) | Derived from SI pp. 60–61: 0.04 mmol imidazole per well against 0.02 mmol aryl bromide (0.039–0.0405 mmol from the stated volumes and concentrations). The paper states no equivalents for it |
| What `Concentration` refers to | The aryl bromide (derived) | Derived from SI pp. 60–61: 0.02 mmol in 350, 200 or 130 µL of solution gives 0.057, 0.10 or 0.154 M. About 75% of each mixture (263, 150 or 98 µL) is then moved onto the base, which keeps the concentrations and gives 3 equiv. base on the transferred 0.015 mmol |
| Temperature | 90, 105, 120 °C | SI p. 61 |
| Atmosphere | Glovebox; sealed 96-well plates | SI pp. 60–61 |
| Yield analysis | UHPLC-MS against 4,4′-di-tert-butylbiphenyl internal standard, with a calibration curve of the isolated product; yields rounded to 2 decimals | Article Methods, PDF p. 10; SI pp. 61–63 |

The ¹⁹F NMR method in the article's Methods (PDF p. 10) belongs to reaction 5, not to this reaction.

For the engine (plan, Section 5): catalyst C(0)/S(0) = 0.045 (Pd atoms per aryl bromide), and t_rxn = 24 h.

## Known issues

- 494 of 1,728 yields are exactly zero (plan, R5; recount in P0.6).
- No replicates (plan, R6).
- The data are public and widely studied, so the dial-0 Shields world is a development and validation world only (plan, R4).
