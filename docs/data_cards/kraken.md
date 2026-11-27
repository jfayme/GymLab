# Data card: kraken descriptors (Supporting Information archive)

**Use:** DFT-level phosphine descriptors for the universal catalogue (plan, Section 4.1) and for new ligand sets (Section 8.4).

**Source:** supplied by the PI: `external/kraken_db/ja1c09718_si_002.zip` (SHA-256 `a99f7c2d95c04f9b3dd0e69dbb1abe7d4da0d8b435e0ee55e2c3baf521555ebf`), the data archive of Gensch, T. et al. A Comprehensive Discovery Platform for Organophosphorus Ligands for Catalysis. *J. Am. Chem. Soc.* **144**, 1205–1217 (2022), https://doi.org/10.1021/jacs.1c09718. The kraken website was not used (PI instruction).

## Archive contents

It was checked with `gymlab.data.archive` (no absolute paths, `..` or links) and extracted to `external/kraken_db/si_002/`: 6 entries, 49.4 MB uncompressed.

| File | Content |
| --- | --- |
| `descriptors.xlsx` | Sheet `DFT_data`: **1,558 ligands × 190 DFT descriptors** (ID, SMILES, descriptors). Sheet `reduced_features_DFT`: PCA and UMAP coordinates of 1,544 ligands. Sheets `XTB_data_noNi` and `XTB_data_Ni`: **xTB-level descriptors** (39 properties × 5 statistics: Boltzmann average, min, max, std, delta), for the free ligands and their Ni(CO)₃ complexes, 1,558 ligands each |
| `descriptormodel_predictions.xlsx` | DFT targets and ML predictions (Ridge, RF, GBR, GP, GCN, meta-model) for **1,540 ligands of the DFT set**. It does *not* contain the 300,000+ ML-predicted ligands of the web database |
| `descriptormodel_scores.xlsx` | Per-descriptor R² and MAE of those models |
| `descriptormodel_trainvaltest_IDs.csv` | Train, validation and test split of the ML models |
| `bag_of_substituents.xlsx` | Substituent-fragment representation of 1,346 ligands |
| `PCA_loadings.csv` | PCA loadings |

The archive holds no licence or README file.

Only `descriptors.xlsx` is copied to `data/raw/kraken/` (SHA-256 `6959fbbe838303408e8c19d2b2149b8c61455669f952b38120b514a74ec5dbaf`).

## Descriptors relevant to the catalogue (sheet `DFT_data`)

Statistics over conformers: `boltz` (Boltzmann average at 298.15 K), `min`, `max`, `delta` (max − min), and `vburminconf` (the value in the conformer with the smallest buried volume) (SI Table S3, SI p. 8). Steric descriptors carry all five; electronic ones only `boltz`.

| Plan descriptor | kraken column(s) | Unit | Source |
| --- | --- | --- | --- |
| %Vbur(min) | `vbur_vbur_min` ÷ 1.8 | Å³ in the file; %Vbur = Å³ / 1.8 | SI p. 12: "the absolute buried volume has to be divided by 1.8"; computed with MORFEUS, Bondi radii × 1.17, 3.5 Å sphere, H excluded |
| Boltzmann-averaged %Vbur | `vbur_vbur_boltz` ÷ 1.8 | as above | SI p. 12 |
| Sterimol B1, B5, L | `sterimol_B1_*`, `sterimol_B5_*`, `sterimol_L_*` | Å | SI p. 9 |
| Cone angle | **not in `DFT_data`**; `cone_angle` in the xTB sheets only | degrees | SI p. 15: computed for the Ni and noNi conformer sets at xTB level; the Ni value is recommended |
| Vmin (P lone-pair region) | `vmin_vmin_boltz` | Hartree | SI p. 19 |
| HOMO energy | `fmo_e_homo_boltz` | Hartree | SI p. 17 table |
| Partial charge on P | `nbo_P_boltz` | none given; listed as "Natural population (ground state)", read as the NPA charge in e | SI p. 18 table |

**Level of theory** (SI pp. 2–3): conformer ensembles from CREST 2.8 at GFN2-xTB. Selected conformers were optimised at PBE-D3BJ/6-31+G(d,p), with single points at PBE0-D3BJ/def2-TZVP (and with SMD(chloroform)). NBO analysis used NBO 7.0.

## Coverage of the Shields ligands

All **12** Shields ligands, and both ligands of the extended set, are in `DFT_data`. They were matched on constitution (canonical SMILES without stereochemistry, confirmed by the InChIKey first block) with `gymlab.descriptors.identity`. The table is in [descriptor_catalogue_v0.md](../descriptor_catalogue_v0.md) (P0.4). Four kraken SMILES (carborane phosphines, IDs 1079–1082) do not parse in RDKit; none is a Shields ligand.

## Terms

The paper, SI and archive state no licence for the descriptor data. The paper is © American Chemical Society. Use inside GymLab is not in question, but publishing worlds or tables that contain kraken values needs the terms confirmed with the authors (plan, Sections 3.4 and 4.4). This is an open question for STOP 0.

**PI decision, 27 November 2026 (D-069).** The descriptor table is published with the paper (SI archive above), so the website may use it: worlds built on kraken values, and the explorer's ligand picker, which shows each phosphine's two model descriptors. The repository rule is unchanged: kraken-derived tables are never committed. The site receives `phosphines_v0.csv` once on its data volume (D-070); it accepts only the table with SHA-256 `50f7f09dfa1288c1ce345a58df13e9c724685e4aad87693cf7d4bb3bff10b41c` (line endings normalised), pinned in `gymlab/descriptors/lookup.py`.
