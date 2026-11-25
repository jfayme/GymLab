# STOP 0: Phase 0 summary for sign-off

Phase 0 (tasks P0.1–P0.7) is complete on `main` (commits 78dd264 … 47cba52; one commit per task, D-001). This report summarises what was delivered and the open questions, and lists where I think the plan needs changing. The details are in the named outputs:

- **Data audit:** [reports/phase0_data_audit.md](phase0_data_audit.md)
- **Reference trajectories:** [reports/phase0_reference_trajectories.md](phase0_reference_trajectories.md)
- **Data cards:** [docs/data_cards/](../docs/data_cards/), with [sources.md](../docs/data_cards/sources.md)
- **Descriptor catalogue:** [docs/descriptor_catalogue_v0.md](../docs/descriptor_catalogue_v0.md); notes for [Shields](../docs/descriptor_note_shields.md) and [HER](../docs/descriptor_note_her.md)
- **Decisions:** [docs/decisions.md](../docs/decisions.md) (D-001 to D-027)

No model was fitted. No interaction, optimum or landscape statistic was computed on real data.

## 1. What each task delivered

| Task | Outcome |
| --- | --- |
| P0.1 Skeleton, schema, CI | Python 3.11 with uv; exact pins in `uv.lock`. The pydantic schema rejects unknown keys and bad cross-references, and validates all three configurations. GitHub Actions runs ruff, mypy (strict) and pytest. **I could not check that CI passes**: the repository is private and `gh` is not installed. Please look at the Actions tab |
| P0.2 Sources, checksums, cards | Six repositories cloned at recorded commits, byte-identical to upstream (CRLF conversion switched off, D-018). 16 data files registered and copied to `data/raw/`, each verified against a committed SHA-256 manifest. The data themselves are git-ignored (D-002). The Burés–Larrosa archive checksum **matches**. The training-set archive was checksummed only |
| P0.3 Dataset facts | **Shields:** 24 h; ArBr limiting; [Pd(allyl)Cl]₂ 2.25 mol% (4.5 mol% Pd); ligand 5 mol%; base 3 equiv.; imidazole 2 equiv. (derived); `Concentration` = [ArBr] (derived), each with a page reference. **HypBO:** P10 in mg and other components in mL of stock within 5 mL; amounts are gravimetric measurements; `Target` = µmol H₂ after 60 min; BB = the robot's 677 valid experiments; the negative NaOH row is in SC (dropped, D-019) |
| P0.4 Catalogue v0 | 1,558 kraken phosphines (**12/12 Shields ligands and 2/2 extended-set ligands covered**), 27 solvents, 13 anions, 8 cations, the HypBO dyes, P10, salts and surfactants. Every value is sourced (web-verified, PI decision), and secondary compilations are flagged. Catalogue-wide median and IQR are stored |
| P0.5 Descriptor notes | Shields: `vbur_min`, `vmin`, `anion_volume`, `cation_radius`, `dielectric`, `kt_beta`; four signed coefficients and the gate direction, each with a reason. HER: latent-state constants and expected signs. Both were written and committed before the audit |
| P0.6 Data audit | Marginal only. Shields: a complete factorial with no duplicates; 494 zeros (28.6%), plus 58 yields in (0, 1%]. HypBO: the BB test tier (70 rows) was drawn first, from inputs only (D-026). The BB zero share is 0.5%, so M6 is not used for the formulation world (D-027) |
| P0.7 Reference trajectories | GP-EI (50 runs × 100) and the human game (50 players, 1,548 experiments). **All four published statistics are reproduced exactly** (28/50, 32/50, 100%, t = 2.99 with p = 0.0035). All 1,548 human experiments match the grid's yields |

## 2. Open questions

**Shields fixed conditions.** All resolved. Two values are *derived* from stated amounts rather than stated in the paper: imidazole at 2 equiv., and `Concentration` meaning the aryl-bromide concentration. Please confirm you accept the derivations (SI pp. 60–61).

**HypBO units and "SC".**
1. **L-cysteine stock.** The labels say 100 g/L and HypBO's code says 50 g/L. The baseline controls (about 0.5 mL in 5 mL) would give 10 g/L at the labelled stock, but the paper states 20 g/L for the baseline (Burger et al., PDF p. 3). This blocks the pH and donor models (Phase 2). **Ask the authors.**
2. **What SC is.** Neither paper describes it. `Who` = SC matches the initials of the HypBO co-author Sam Carruthers, but nothing states it. SC uses more components per row than BB, and its maximum is 33.2 against BB's 21.1. **Ask the HypBO authors.** Meanwhile validate on BB (plan, Section 15).
3. HypBO's paper says its emulator data had **1,119** observations; the files have **1,109**.
4. The last **14 rows of the Burger SI data** match no BB row.
5. Which data trained HypBO's stored emulator. The published recipe reads a file that does not exist (`her_data_sc.csv`), so this must be settled before P2.4.
6. PVP molar mass (grade not stated).
7. Confirm dropping, rather than zeroing, the SC row with NaOH = −0.08 mL (D-019).

**kraken coverage.** Complete for Shields, so no xTB correction is needed now; the correction plan for later ligand sets is in the Shields note. kraken's descriptors are DFT-level, except the cone angle, which kraken gives only at xTB level.

**Licences and terms.**
- All six repositories are MIT. **Auto-VTNA's licence file is an unfilled template** ("[year] [copyright holders]"); confirm with its authors before porting the VTNA core (P3.8).
- The **kraken SI archive and the Burger SI data state no licence**. Using them inside GymLab is not in question, but **releasing worlds or tables that contain kraken values needs the authors' permission** (plan, Sections 3.4 and 4.4).
- Nothing third-party is committed.

## 3. Where I think the plan is wrong or underspecified

1. **The two Shields solvent descriptors are nearly collinear in the design.** Over the four Shields solvents, ε and Kamlet–Taft β correlate at r = 0.86, and ε with π* at 0.99. Rule 4.2.4 checks correlation over the catalogue class (there r = 0.49, which passes), but identifiability depends on the levels in the design. With 3 degrees of freedom, two solvent slopes will hardly separate. I kept both, as Section 4.4 asks, with β unsigned. **Recommendation:** amend rule 4.2.4 to check the design levels too, and decide whether to keep `kt_beta` or leave its share to the solvent random effect.
2. **Appendix B's `homo` should be `vmin`** for the ligand electronic descriptor. Vmin is localised on the P lone pair, while the HOMO of biaryl phosphines may sit on the arene. Over the 12 ligands, Vmin is also less confounded with `vbur_min` (−0.49 against +0.64) (D-024).
3. **"Molar absorptivity at the irradiation wavelength"** (Section 4.1) is undefined for the HypBO world. Its lamp is broadband (LED 400–700 nm plus BL368 UV tubes), so the light-share latent state must integrate dye spectra over the lamp spectrum (Burger SI Fig. S24). That is extra work in P2.1.
4. **R11 overstates the column-name problem.** Between the BB, combined and SC files the stock labels differ only in spelling. The real discrepancy is between the data labels, HypBO's code (50 g/L) and the paper's baseline arithmetic, and only for L-cysteine.
5. **R6 misses that HypBO has replicates.** BB contains 84 baseline replicates, the only replicates in either chemistry. As validation-tier rows they cannot inform a prior. **Suggestion:** allow a fixed number of baseline replicates in every HypBO calibration subsample (a real lab would run them too), so the noise model is identified from replicates rather than from the prior alone.
6. **Strata for the HypBO test split** are unspecified (Section 6.6). I used campaign fifth × control/search row, drawn from inputs only (D-026). Please confirm.
7. **Reading the papers exposes the executor to published results** (D-025). To resolve facts I had to read passages that also report outcomes: a top-condition remark in the Shields SI, and Burger et al.'s best formulation and selected components. Both descriptor notes disclose this, and signs motivated only by published outcomes are left unsigned. **Recommendation:** for future chemistries, have the fact extraction done by someone (or a separate agent) who does not write the descriptor notes, or give the executor the methods sections only.
8. The plan names a **"volcano operator"** (Section 6.5) but never defines it. The schema rejects it until it is defined (D-004).

## 4. Environment issues for Phase 1

- **Windows Smart App Control** blocks unsigned native libraries without reputation. RDKit is pinned to 2025.3.3, the only version found that loads fully (D-016). `checks/native_imports.py` reports any blocked module; the same applies to your other project.
- **xTB** has no Windows wheel (D-011), so run the xTB correction on Linux or Barkla.
- **PyMC's C backend** is unavailable (no g++). Sample with nutpie or NumPyro on JAX (D-012). A jitted, vmapped Kvaerno5 solve in float64 runs.

## 5. Decisions needing your confirmation

D-004 (volcano operator), D-019 (drop the negative NaOH row), D-024 (Vmin over HOMO, and the four signed coefficients), D-026 (HypBO test-split strata), the solvent-descriptor choice (item 3.1), and the HER pH sign (signed or unsigned; HER note). The decisions already marked "to confirm" in the plan (R8: AUC ≥ 0.70; viewer access; the kinetic-mode placement) stay open for Phase 1.

**Waiting for sign-off before Phase 1.**
