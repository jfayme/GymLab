# Shields model, version 3: proposal for sign-off (STOP)

Written by Claude Code on 27 November 2026 for the PI. **Nothing here is implemented or run.** Version 3 would be the third of the five validation versions the failure protocol allows (plan, Section 7).

## Why a version 3

- Version 2 passed M1–M8 on 38 usable fits (D-061). M9 failed: the worlds' best region is too broad, so optimisers find it about twice as fast as on the real grid (D-064).
- The version 2 reference fit on all 1,728 points did not converge (R̂ 2.41; D-069).
- The PI decided on 27 November that the solvent descriptors should come from the Lapkin set (D-069). That changes the model, so it needs a new version.

**The rule that shapes this proposal.** Section 7: a change must be "justified by calibration-subsample evidence or a chemical argument, never by validation scores". M9 and the reference fit both read the full grid, which includes every validation row. Their findings therefore cannot justify a change on their own. Each change below states a justification that stands without them. Where none exists, the change is not proposed, even if the full-grid finding suggests it.

## Proposed changes

| # | Change | Justification that stands without validation data | Where the idea came from | Confidence it helps |
| --- | --- | --- | --- | --- |
| 1 | **Solvent descriptors:** dielectric constant and Lapkin's hydrogen-bond-acceptor area (HBA) replace dielectric and Kamlet–Taft β | Coverage: 458 solvents instead of 25 with a measured β. A design reason, not a score | PI decision (D-069) | — (not a fix) |
| 2 | **Noise that shrinks towards 0% and 100%,** with one total scale and a split | Measurement argument: a yield is bounded, so near full conversion it cannot scatter by ±15 points. Calibration evidence: the rejected fits of version 2 mix poorly along the ridge between the two noise scales, σ_rel is set by its prior in 98% of fits, and SBC flagged it (D-061) | Calibration fits and SBC (D-061); M9 showed the same mechanism on the full grid (D-064), not used | Medium-high |
| 3 | **Ligand effects with heavier tails** (Student-t, ν = 4, instead of normal) | Chemical argument: in catalyst screens one or two ligands often outperform the rest by far, and a normal residual fitted to 50 points shrinks such a ligand towards the others | M9's diagnosis on the full grid (one exceptional ligand; D-064), which cannot count | Medium; adopt only if the chemical argument convinces you on its own |
| 4 | **Reference fit procedure** (the development world only, not the validated model): several starts and a pre-registered rule for split chains | The full-data posterior is multimodal (D-069). The reference fit never enters validation claims (plan, R3), so changing its procedure touches no claim | Reference fit (D-069) | High that it gives a usable development world, or states clearly why not |
| 5 | **Bookkeeping:** state that "R̂ ≤ 1.01" means R̂ below 1.015 after rounding; flag sensitivity moves of the M3 share by count, not by 0.05 | Both are definitions, set before any run | D-061, D-064 | High that they are right; low impact |

### 1. Solvent descriptors from the Lapkin set

- **Source.** Amar, Schweidtmann, Deutsch, Cao and Lapkin, *Chem. Sci.* 2019, 10, 6697–6706, CC BY 3.0 (p. 6697). Its SI workbook (`external/lapkin/c9sc01844a2_suppl.xlsx`) gives 458 solvents with CAS numbers, dielectric constant, dipole moment, melting and boiling points, and three COSMO-RS σ-profile areas. These are the areas under the profile in three segments split at σ = ±0.010 e Å⁻² (COSMOtherm, BP-TZVP; p. 6700). HBA is the segment above +0.010 e Å⁻², the hydrogen-bond-acceptor region.
- **The four Shields solvents are all there,** matched by CAS number:

  | Solvent | CAS | Dielectric (Lapkin) | HBA | Kamlet–Taft β (catalogue) |
  | --- | --- | --- | --- | --- |
  | p-xylene | 106-42-3 | 2.3 | 0.00 | 0.12 |
  | butyronitrile | 109-74-0 | 20.7 | 1.36 | 0.40 |
  | butyl acetate | 123-86-4 | 5.01 | 1.78 | 0.45 |
  | DMAc | 127-19-5 | 37.78 | 1.84 | 0.76 |

- **HBA is not β.** On the 22 catalogue solvents found in the Lapkin set, the rank correlation between HBA and β is 0.71 (Pearson 0.78). HBA separates solvents with no acceptor site (all 0) from the rest well, but ranks the basic ones differently. For example, 1,4-dioxane has a high HBA (1.86) and a low β (0.37), and the alcohols have low HBA and high β. On the Shields four the order is the same, but butyl acetate and DMAc become nearly equal (1.78 against 1.84, where β gives 0.45 against 0.76). A world built on HBA is a different, equally defensible chemistry, not the same one with more solvents.
- **Dielectric.** Lapkin's values come from the same source as the catalogue's (Stenutz) and agree within 0.5 for 21 of 22 solvents.
- **Catalogue.** The solvent class of the descriptor catalogue becomes the Lapkin set (catalogue version 1). Its median and IQR are recomputed over the 458 solvents, as the rule for every class requires (Section 4.3). This also rescales dielectric, so the standardised values of the Shields solvents change.
- **A caution from the reference fit.** Its chains disagreed on the *sign* of the turnover and side-reaction slopes on β: −2.4 against +2.1, and −3.2 against +2.6 (D-069). The reason is structural and holds whatever the data say. With four solvents, an intercept, two solvent slopes and a residual for each solvent are close to unidentifiable. Swapping β for HBA keeps that structure. If you want to weaken it, the plan's own sensitivity variant uses dielectric alone (`alternative_descriptors`). I do not propose that here, because it reverses your choice. It is listed under decisions.

### 2. Noise that shrinks towards the ends

- **Now:** σ = σ_abs + σ_rel·μ. The scatter grows with the true yield and is largest at 100%.
- **Proposed:** σ(μ) = σ_tot · √(w + (1 − w) · 4p(1 − p)), where p = μ / 100.
  - σ_tot is the largest scatter, reached at p = 0.5, and w ∈ (0, 1) sets the floor at both ends (σ_tot·√w).
  - One scale and one share replace two scales that trade off against each other. The censoring at the detection limit and at 99.5% stays.
- **Priors** (log-normal for σ_tot, beta for w) are set before any fit by the universal prior predictive rules (D-051) and checked by SBC, as for version 2.
- **The same form drives the worlds.** World noise (`measurement.py`) uses the fitted σ(μ), so near-best readings no longer scatter by ±15 points.

### 3. Heavier-tailed ligand effects

- The ligand's standardised residual would follow Student-t with ν = 4, the same ν the robust likelihood already uses, times τ. Base and solvent residuals stay normal: their levels are few and nothing argues for tails.
- **Honest origin.** The idea came from M9's diagnosis: the real grid's best region is one ligand, CgMe-PPh, and the fitted worlds spread it over about three (D-064). That observation reads validation rows and does not count. Adopt this only if the chemical argument (privileged ligands are common in screens) is enough for you on its own. Otherwise leave it out of version 3.

### 4. A reference fit that can say why it fails

- **Procedure** (pre-registered; development world only):
  1. Find the posterior mode from 20 seeded optimiser starts.
  2. Run 8 chains, started near the best mode with seeded jitter.
  3. Accept on the usual diagnostics (R̂ ≤ 1.01, bulk ESS ≥ 400, no divergences, E-BFMI > 0.3).
  4. If the chains still split, record each group's mean log density and parameters. The development world uses the highest group only if it is at least 10 log-density units above every other, as in D-069, where the gap was about 35. Otherwise no fitted worlds, and the report says why.
- **Why not a model change** such as removing the decomposition's descriptor slopes: there is no calibration-subsample evidence for it. All 22 rejected 50-point fits of version 2 had R̂ between 1.00 and 1.05 (recorded diagnostics), with no sign of trapped chains, so the problem appears only with all 1,728 points. A structure change motivated by a full-data fit would let validation rows shape the model.

## Not proposed, and why

- **A soft gate, or a lower bar for keeping gates** (ideas 4–5). No calibration evidence that a gate is needed at 50 points. Adding one now would make version 3 harder to read. Keep for later, tested on simulated worlds first.
- **Removing the decomposition's descriptor slopes.** See change 4.
- **A single solvent descriptor.** See change 1. Your decision.
- **A retry with longer chains when R̂ alone fails** (idea 6). In the case examined the doubled-draw retry did not help (D-061).

## Checks that need no new version (can run now)

- **GP-EI on the real grid with EDBO's exact settings** (idea 8). It settles whether part of M9's gap is our optimiser's fault. It changes no model and reads no validation score.
- **Dial study, rerun on version 3 worlds** once they exist (D-068).

## What version 3 would cost

- Prior predictive check, SBC (100 fits), validation (100 subsamples, about 30 hours on 14 workers), P1.8 (reference fit with the new procedure and the 8 sensitivity variants), M9 and M10: about two days of this computer.
- Everything pre-registered before the first fit: configuration version 3, priors SHA-256, catalogue version 1, commit, seeds; logged in `docs/validation_log.md`.

## Decisions for the PI

1. Change 1, solvent descriptors dielectric and HBA from the Lapkin set: **confirm**, knowing HBA is not β, or choose dielectric alone.
2. Change 2, the noise form: **approve or reject**.
3. Change 3, heavier-tailed ligand effects on the chemical argument alone: **approve or reject**.
4. Change 4, the reference-fit procedure: **approve or reject**.
5. Change 5, bookkeeping: **approve or reject**.
6. Run the EDBO-settings GP-EI check now: **yes or no**.
