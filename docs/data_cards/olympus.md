# Data card: Olympus datasets for the generality tests (P1.11, P1.12)

**Tier:** calibration and validation for P1.11 (one full grid, the same protocol as Shields); a single fit with module comparison for P1.12. No test tier is defined yet; one must be drawn from inputs only before any fit, as for HypBO (Section 6.6).

**Source:** Olympus, git commit `440b6b58ebfcaa2391cff7e94b570fb4fda98d68` (origin `https://github.com/the-matter-lab/olympus`), folder `src/olympus/datasets/`. Licence: MIT. Only the data files are copied (`gymlab.data.raw`, checksums in `data/raw/MANIFEST.sha256`). Olympus itself is never installed in the main environment (CLAUDE.md).

## Files in `data/raw/olympus/`

Each dataset folder holds `data.csv` (no header: the parameters in `config.json` order, then the objectives), `config.json` and `description.txt`. `suzuki_edbo` also holds `descriptors_dft.csv` (long format: type, option, descriptor name, value).

| Dataset | Rows | Parameters | `data.csv` SHA-256 |
| --- | --- | --- | --- |
| `suzuki_edbo` | 3696 | electrophile (4 levels), nucleophile (3 levels), base (7 levels), ligand (11 levels), solvent (4 levels) | `0aefcd2d26b35b63…` |
| `buchwald_a` | 792 | aryl_halide (3 levels), additive (22 levels), base (3 levels), ligand (4 levels) | `b9a22a2b71887420…` |
| `suzuki_i` | 89 | ligand (8 levels), res_time [60, 600], temperature [30, 110], catalyst_loading [0.498, 2.515] | `bfee0312d4371ec4…` |
| `suzuki_ii` | 91 | as `suzuki_i`; catalyst_loading [0.492, 2.516] | `6df9fbc68a2141d6…` |
| `suzuki_iii` | 88 | as `suzuki_i`; catalyst_loading [0.499, 2.513] | `fc47726b9ff78bca…` |
| `suzuki_iv` | 88 | as `suzuki_i`; catalyst_loading [0.489, 2.51] | `df80b7af2df0b906…` |

Full SHA-256 values are in the manifest.

## What each dataset is (from its `description.txt`)

- **`suzuki_edbo`:** the Suzuki–Miyaura grid of Perera et al., *Science* 359, 429–434 (2018), with the EDBO-style DFT descriptors that Olympus ships. 4 × 3 × 7 × 11 × 4 = 3,696, the complete grid. All five factors are categorical. No temperature or concentration varies.
- **`buchwald_a`:** Buchwald–Hartwig case "a" (Y = CH, Z = CH, R = CF₃) of Ahneman et al., *Science* 360, 186–190 (2018). 3 × 22 × 3 × 4 = 792, the complete grid. All four factors are categorical; the 22 additives are isoxazoles.
- **`suzuki_i` to `suzuki_iv`:** Suzuki couplings in flow with yield and turnover number, as packaged for Olympus; they appear to be the four cases of Reizman et al. Each has about 90 points. Residence time is in seconds (60–600, flow), temperature in °C, and catalyst loading in mol%. These are the only sets here where loading and time vary.

## Open questions

1. **P1.11 dataset.** Section 14 allows either the Perera grid ("with DFT descriptors") or one Ahneman set. Perera is the larger grid and comes with descriptors. Its electrophiles and nucleophiles are not in the universal catalogue, so either the shipped DFT table becomes a catalogue class (scaled catalogue-wide over that table) or those factors enter as random effects only. To decide before the configuration is written.
2. **Neither grid varies temperature or concentration.** The current calibration model and encoder assume a temperature factor (Shields). "No code changes" (the P1.11 acceptance) therefore fails as the code stands. Making the encoder and model drop absent condition terms is a code change, recorded as such.
3. **Reizman ligands are anonymised** (L0–L7) and have no structures, so they enter as random effects only, unless the original paper's precatalyst list identifies them. Which Reizman case `suzuki_i` to `iv` are, and which substrates they use, is to be confirmed against the original paper. No PDF of it is in `external/papers/` yet.
4. **Resolved (26 Nov 2026, marginal ranges only):** Reizman yields are percentages (minimum 0.1 to maximum 47.6–99.8 across the four cases, no exact zeros). Ligand L7 occurs in none of the four cases (L0–L6 do), though `config.json` lists it. The definition of turnover is still to be checked against the paper. The folders `dataset_suzuki_*/raw/` hold pickles (`dataset_i.pkl`), which are never copied or loaded.
