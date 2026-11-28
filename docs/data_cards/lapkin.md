# Data card: Lapkin solvent descriptor library

**Source:** supplied by the PI in `external/lapkin/` (27 Nov 2026). Amar, Y.; Schweidtmann, A. M.; Deutsch, P.; Cao, L.; Lapkin, A. Machine learning and molecular descriptors enable rational solvent selection in asymmetric catalysis. *Chem. Sci.* **2019**, 10, 6697–6706. https://doi.org/10.1039/c9sc01844a. Licensed under CC BY 3.0 (article, p. 6697).

| File | SHA-256 | Content |
| --- | --- | --- |
| `c9sc01844a2_suppl.xlsx` | `a362cc2af3f8332767b93feaf8645b6d9ee2330157828176570a2dd1f4e707d2` | Sheet "molecular descriptors library": 458 solvents × 22 columns (names, CAS number, formula, physical properties, dielectric constant, dipole moment, melting and boiling points, COSMO-RS σ-profile areas HBD / neutral / HBA) |
| `lapkin solvent.pdf` | `1b1559998fde9b6dda594e944ca9fadac9513d96e2c5d0844ce64af72e69df65` | The article |
| `c9sc01844a1_suppl.pdf` | `0ade083a74845f28fc15d44274c62599794cd52044efeabeabd31819f174c8c9` | Supplementary information |

## Use in GymLab (D-069, D-075)

- Solvent class of descriptor catalogue v1: `dielectric` and `hba`. HBA is the area of the COSMO-RS σ-profile above +0.010 e Å⁻², the hydrogen-bond-acceptor region (COSMOtherm, BP-TZVP; article p. 6700).
- The full table is written to `data/processed/descriptors/solvents_lapkin_v1.csv` (git-ignored). Only the catalogue's own solvents' HBA values (22 of 27 matched by name) and the scaling statistics over all 458 are committed (`gymlab/descriptors/tables/catalogue_v1.yaml`, `scaling_v1.json`).
- **Structures for new solvents (D-093).** SMILES from PubChem (PUG REST) by CAS number, for the 126 solvents that pass the data filters (HBD, boiling and melting points, elements); only CAS numbers were sent, on 28 Nov 2026. A SMILES is accepted only if its formula matches Lapkin's. Two CAS numbers lost their leading zeros in the workbook (90-4-0, 141-5-9) and gave no structure. Table `data/processed/descriptors/solvents_lapkin_smiles_v1.csv` (git-ignored), SHA-256 `acbd59dac083076c5c9594b9ca139a385449326e229e9720571f9d5f757bcfd9`; rebuilt by `python -m gymlab.worlds.components fetch-solvents`.
- HBA is not Kamlet–Taft β: rank correlation 0.71 over the 22 catalogue solvents in both sets (D-071).
