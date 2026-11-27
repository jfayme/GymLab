# Shields model, version 3: proposal for sign-off (STOP)

Written by Claude Code on 27 November 2026 for the PI; **updated the same evening (D-073)** with the mechanistic-share finding, the one-hot ablation, the corrected GP-EI and a code review. **Nothing in version 3 is implemented or run.** Version 3 would be the third of the five validation versions the failure protocol allows (plan, Section 7).

## Why a version 3

- Version 2 passed M1–M8 on 38 usable fits (D-061). M9 failed: the worlds' best region is too broad, so optimisers find it about twice as fast as on the real grid (D-064).
- The version 2 reference fit on all 1,728 points did not converge (R̂ 2.41; D-069).
- The PI decided on 27 November that the solvent descriptors should come from the Lapkin set (D-069). That changes the model, so it needs a new version.
- **Calibrated worlds are not mechanistic enough (D-073).** In version 2's fitted worlds, the descriptors explain about a fifth of the variation in the turnover rate; the plan's floor is half. Almost all of the rest is each ligand's own correction. The PI made this the central aim of version 3 (change 6).

**The rule that shapes this proposal.** Section 7: a change must be "justified by calibration-subsample evidence or a chemical argument, never by validation scores". M9 and the reference fit both read the full grid, which includes every validation row. Their findings therefore cannot justify a change on their own. Each change below states a justification that stands without them. Where none exists, the change is not proposed, even if the full-grid finding suggests it.

## Proposed changes

| # | Change | Justification that stands without validation data | Where the idea came from | Confidence it helps |
| --- | --- | --- | --- | --- |
| 1 | **Solvent descriptors:** dielectric constant and Lapkin's hydrogen-bond-acceptor area (HBA) replace dielectric and Kamlet–Taft β | Coverage: 458 solvents instead of 25 with a measured β. A design reason, not a score | PI decision (D-069) | — (not a fix) |
| 2 | **Noise that shrinks towards 0% and 100%,** with one total scale and a split | Measurement argument: a yield is bounded, so near full conversion it cannot scatter by ±15 points. Calibration evidence: the rejected fits of version 2 mix poorly along the ridge between the two noise scales, σ_rel is set by its prior in 98% of fits, and SBC flagged it (D-061) | Calibration fits and SBC (D-061); M9 showed the same mechanism on the full grid (D-064), not used | Medium-high |
| 3 | **Ligand effects with heavier tails** (Student-t, ν = 4, instead of normal) | Chemical argument: in catalyst screens one or two ligands often outperform the rest by far, and a normal residual fitted to 50 points shrinks such a ligand towards the others | M9's diagnosis on the full grid (one exceptional ligand; D-064), which cannot count | Medium; adopt only if the chemical argument convinces you on its own |
| 4 | **Reference fit procedure** (the development world only, not the validated model): several starts and a pre-registered rule for split chains | The full-data posterior is multimodal (D-069). The reference fit never enters validation claims (plan, R3), so changing its procedure touches no claim | Reference fit (D-069) | High that it gives a usable development world, or states clearly why not |
| 5 | **Bookkeeping:** state that "R̂ ≤ 1.01" means R̂ below 1.015 after rounding; flag sensitivity moves of the M3 share by count, not by 0.05 | Both are definitions, set before any run | D-061, D-064 | High that they are right; low impact |
| 6 | **Describe ligands so that descriptors can carry the ligand effect:** a ligand correction structured by a richer kraken descriptor set (6a), and richer ligand descriptors offered to each subsample's own structure selection (6b) | Design: 12 ligands described by 2 numbers. Calibration evidence: in version 2's fits the ligand's own correction carries 53–68% of the turnover rate's variation, and its descriptors 7–13% of the ligand effect. These come from fitted parameters and the design grid, with no validation outcome | The mechanistic-share check (D-073), confirmed under all three definitions | Medium that the share rises clearly; high that kraken ligands then behave less at random |
| 7 | **Protocol corrections from the code review:** k-fold scoring for gates the screen proposes; M3 also on validation rows only; censoring that matches how readings are produced; one name per mechanistic-share definition | Each is a methodological correction, made before any version 3 score | Gemini's review, each point checked in the code (D-073) | High that they are right; low to medium effect on the scores |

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

### 6. Ligand descriptors that carry the ligand effect (the central change)

**What was found** (D-073). Three versions of "mechanistic share" exist in the code; under each of them the calibrated worlds fall far below the plan's 0.5, and far below the prior worlds that the website, the dial study and the kraken ligands use:

| Definition | Calibrated (12 version 2 fits; median) | Prior (12 draws; median) |
| --- | --- | --- |
| ln k′_cat, mechanistic part including temperature and concentration (`worlds/dials.py`) | 0.33 | 0.75 |
| ln k′_cat, descriptor terms only | 0.19 | 0.59 |
| ln yield, without the residual effects (`viz/fingerprint.py`) | 0.24 | 0.60 |

Where the rest sits, over the 38 accepted version 2 fits (share of the summed variance of ln k′_cat's parts; one draw, then the posterior mean):

| Part | One draw | Posterior mean |
| --- | --- | --- |
| **The ligand's own correction** | **0.53** | **0.68** |
| Ligand descriptors (vbur_min, vmin) | 0.07 | 0.05 |
| Base and solvent descriptors | 0.10 | 0.12 |
| Ligand × base corrections | 0.08 | 0.03 |
| Base and solvent corrections | 0.03 | 0.01 |

Within each factor, the descriptors explain 7–13% of the ligand effect and 72–88% of the base and solvent effects. Base and solvent have four levels each, so two slopes reproduce four values almost by construction; that part is not evidence that their descriptors matter.

**The one-hot ablation agrees** (D-049's control, run as a ninth sensitivity variant on the 20 P1.8 subsamples; logged before it ran). With every descriptor removed, the model predicts as well as version 2: M1 0.73 against 0.72, M2 0.40 against 0.42, M5 0.90 against 0.89, M6 0.91 against 0.91, M3 in the top 5% 53% against 58%. At 50 experiments the descriptors add nothing measurable. The predictive skill, and the M8 advantage over the GPs, come from the per-chemical corrections, the kinetic form and the censored likelihood. **This result reads validation scores, so under Section 7 it is reported, not used to justify the change**; the justification is the design and the decomposition above.

**Why it matters for the project.**
- A kraken ligand swapped into a calibrated world (D-070) gets its correction drawn at random, at the world's scale, and that correction carries most of a ligand's effect. So it behaves mostly at random, not as its structure suggests.
- Dial ranges and difficulty measured on prior worlds may not carry over to calibrated worlds.
- An agent cannot learn ligand chemistry from a world whose ligand differences are mostly unstructured.

**Proposed** (each choice made inside each subsample's selection, on its own calibration rows, so no validation row shapes it):
- **6a. A ligand correction structured by descriptors.** Replace the independent per-ligand corrections with a Gaussian-process correction over a richer set of standardised kraken descriptors, pre-registered by chemical argument:
  - steric: vbur_min, vbur_boltz, cone angle, Sterimol B1, B5 and L;
  - electronic: vmin, HOMO energy, NBO charge at phosphorus.

  Similar ligands then share their correction, and a new kraken ligand inherits it from its neighbours instead of drawing at random. The remaining independent correction keeps a small scale.
- **6b. Richer slopes, offered and not imposed.** The same descriptors enter the selection as candidate linear terms under a shrinkage prior (horseshoe), chosen by k-fold inside each subsample. The model keeps them only where the calibration data support them.
- **6c. One definition, reported on two parts.** "Mechanistic share" becomes one quantity: ln k′_cat variance explained by descriptor terms, conditions excluded, on the posterior mean. It is reported separately for the parametric part and for the descriptor-structured correction of 6a. Whether the plan's 0.5 floor applies to calibrated core worlds, or only to generated ones, is your decision.

**What would show success:**
- the descriptor share rises clearly on calibration fits;
- predictions do not get worse (M1–M8 as before);
- P1.9, run once on the final model, predicts the two new ligands better than random effects drawn from the prior.

**What it costs:** a GP over 12 ligands adds a few parameters (lengthscales and scale) and slows each fit, perhaps two-fold. Prior predictive checks and SBC must cover it before validation.

#### Choosing the ligand descriptors with ROBERT's curation (PI request, 27 November)

The PI asked why only two ligand descriptors are used, and proposed applying ROBERT's descriptor selection and keeping every descriptor that passes.

- **Why two today.** The plan caps a base world at three descriptors per component class and six in all, "because of identifiability" (Section 4.2, rule 1; R2). The Phase 0 descriptor note chose vbur_min and vmin by chemical argument (`docs/descriptor_note_shields.md`).
- **What ROBERT does** (`external/robert/robert/curate.py`, defaults in `argument_parser.py`):
  1. it removes duplicates and constants;
  2. it removes a descriptor whose R² with another exceeds 0.7 (`thres_x`);
  3. a filter on correlation with y is off by default, "only suggested for MVL";
  4. when descriptors still outnumber **one-third of the data points**, recursive feature elimination with 5-fold cross-validation, repeated 10 times (RFECV), cuts them to that number (`utils.py`, `num_descriptors = round(len(y) / 3)`).
- **Step 2 applied to kraken now** (no outcome read; the step is unsupervised). Kraken's DFT table has 190 numeric descriptors per phosphine. After removing incomplete, constant and duplicate columns, **82 survive** ROBERT's correlation filter over all 1,558 phosphines. But over the 12 Shields ligands alone, 211 of the surviving pairs are again correlated above R² 0.7: twelve points cannot tell 82 descriptors apart.
- **Why "keep all that pass" would mislead.** The ligand effect in a fit is informed by 12 ligands, not by 50 reactions: each descriptor has only 12 distinct values. With 11 or more ligand descriptors, any 12 ligand effects are fitted exactly. The mechanistic share would then reach 100% by construction, without any chemistry behind it, and kraken ligands would be extrapolated through slopes fitted to noise. ROBERT itself never keeps everything that passes the correlation filter. Its own one-third rule, applied at the level where the information sits (12 ligands), allows **at most 4** ligand descriptors.
- **Proposed instead (a ROBERT-style pipeline adapted to GymLab's rules):**
  1. **Unsupervised curation over the whole catalogue** (ROBERT's steps 1–2; no outcome; done above): 82 descriptors.
  2. **Representatives chosen automatically, for any chemistry** (PI question, 27 November). Each catalogue class is curated and standardised (catalogue median and IQR), then reduced by principal components. Keep the components that explain 90% of the class's variance, then take for each component the descriptor that loads most heavily on it and is not yet taken (Jolliffe 1972, method B4).
     - The method reads no outcome and needs no chemical judgement.
     - The catalogue's own correlation structure sets the number of candidates.
     - It runs unchanged on phosphines, Lapkin's solvents, bases or substrate analogues.
     - A chemist may swap a representative for a more interpretable member of the same component, with a reason recorded.

     For kraken: 12 components explain 80% of the variance, **22 explain 90%** and 36 explain 95%. The 22 representatives cover steric bulk and its distribution, Sterimol parameters, pyramidalisation, frontier orbitals, NBO occupancies and charges, quadrupole and field-gradient terms, and the dipole moment. Six of their pairs are still correlated above R² 0.7 on the 12 Shields ligands. The 90% level is a convention, set before any fit; 80% and 95% would be reported as sensitivity.
  3. **Selection inside each calibration subsample, never on the full grid** (ROBERT's step 4 uses y, so here it runs on calibration rows only, through the DataGuard). RFECV with NUTS fits is infeasible (hundreds of fits per subsample). Its Bayesian counterpart is a regularised horseshoe prior on the candidate slopes, fitted once per subsample. The descriptor-structured correction (6a) uses the same candidates.
     - **No fixed number of selected descriptors.** The hard limit is mathematical: with L distinct levels (12 ligands), at most L − 1 slopes can be told apart. How many can be recovered *reliably* depends on L, on the number of experiments and on the noise. It is measured, not assumed, by the data-requirements study below, which also sets the horseshoe's prior expectation of active descriptors. (An earlier draft used ROBERT's one-third rule, at most 4 from 12 ligands; that rule is a heuristic for ML models, not a measured limit here.)
  4. **The one-hot control as a standing check.** In each subsample, the descriptor model is compared by k-fold elpd, on calibration rows only, with the same model without descriptors (D-049's control). Where it does not win, the report says the descriptors carry no information there.
- **What it needs from you.** Offering 12–15 candidates exceeds the plan's "at most three per class" for candidates, though the selected set stays at ≤ 4 effectively. That is a deviation from Section 4.2 for your decision.
- **Honest expectation.** With 12 ligands, no selection method can identify more than a few ligand descriptors. If the Shields ligand differences are not structured by any computed descriptor, the share will stay low, and the report will say so. The real test of whether descriptors extrapolate is P1.9, run once on the final model.

#### More data makes the gap clearer, not smaller (stored version 2 fits; parameters only)

| Calibration points | Accepted fits | Descriptor share of ln k′_cat | Ligand effect explained by its descriptors | Ligand correction's share | τ_ligand |
| --- | --- | --- | --- | --- | --- |
| 25 | 11 | 0.37 | 0.11 | 0.46 | 0.93 |
| 50 | 38 | 0.22 | 0.07 | 0.60 | 1.25 |
| 100 | 14 | 0.13 | 0.04 | 0.72 | 1.55 |

With few points the priors make the descriptors look responsible. As data accumulate, they reveal large ligand-to-ligand differences that vbur_min and vmin do not explain. Prediction improves (M1 0.42 → 0.69 → 0.83, learning curve) while the mechanistic share falls. The gap is not a small-data artefact: these two descriptors do not carry the Shields ligand effect. This is calibration-side evidence for change 6.

### The data-requirements study (PI's proposal, 25–27 November)

50 calibration points was an example: can a typical catalysis paper, without a full factorial grid, support a valid world? The question deserves a measured answer, given in both the **number of experiments** n and the **number of distinct levels** L of each component. More reactions pin down each ligand's effect; only more ligands teach which descriptors matter.

- **Arm A, real data** (part of version 3's validation, logged). Learning curve at n_cal = 25, 50, 100, 200, 400 and 800. The rest of the grid is the validation tier, which at 800 still holds 928 points. 10 subsamples per size, random and space-filling. Measured at each size:
  - M1–M8;
  - the mechanistic share;
  - which descriptors the horseshoe selects, and how stable that selection is across subsamples.
- **Arm B, simulated worlds with known truth** (no real outcome, so it can legitimately shape version 3's choices). Factors:
  - L = 6, 12, 24 or 48 kraken ligands;
  - k = 1, 2, 4 or 8 truly active ligand descriptors among the 22 candidates;
  - n = 25 to 400;
  - two noise levels.

  Measured: whether the active descriptors are recovered (precision and recall), whether their signs are right, how close the recovered mechanistic share is to the truth, and prediction for **new** ligands, the extrapolation that kraken worlds need.
- **Output: a recommendation table.** For a world with a given number of components and active descriptors, the n and L needed to:
  1. predict (M1 ≥ 0.6);
  2. recover trends (sign recall ≥ 0.8);
  3. extrapolate to new ligands.

  The thresholds are those of the plan and of D-061; the table would be published with the method.
- **Cost.** Arm A is about 60 fits; the 800-point fits take minutes each. Arm B is about 800 fits at 10 seeds per cell, one to two days on 14 workers. A reduced design (L and k fully crossed, n at three levels) halves that.

### How version 3 addresses M9's broad best region

M9 failed because optimisers, random search included, find the worlds' best region far faster than the real one. The worlds have about 62 near-best conditions as measured, against 18 on the real grid (D-064). Two causes, and the changes aimed at each:

| Cause (D-064) | Size in version 2's worlds | Version 3 change |
| --- | --- | --- |
| Noise near 100% lifts many good conditions to the top | about 40 near-best noise-free → about 62 as measured | **Change 2:** noise that shrinks towards 0% and 100% |
| The top is spread over about three ligands, where the real grid has one exceptional ligand, because a normal ligand correction fitted to 50 points shrinks a standout ligand | about 40 even without noise, still twice the real 18 | **Change 3:** heavier-tailed ligand effects; **change 6:** descriptors that can single a ligand out |

The GP-EI rerun (below) rules out the optimiser as the cause. One limit is deliberate: M9 reads the real grid, so no change is tuned *towards* M9. Each rests on its own argument, and M9 on version 3's worlds reports whether the top narrowed.

### 7. Protocol corrections from the code review (Gemini, 27 November; each point checked in the code)

- **Screened gates scored by k-fold.** A gate proposed by the cliff screen is scored by PSIS-LOO on the same 50 points whenever the Pareto check passes, which flatters it. Any candidate with a per-fold re-screen will be scored by k-fold. This optimism stays inside the calibration data; no version 2 gate was kept, so no version 2 result is affected.
- **M3 on validation rows only, reported beside the full-grid M3.** M2 and M3 rank the whole grid, the 50 calibration points included. A model that reproduces its own points can "find" the optimum among them (at 50 points, a top-5% point is in the calibration set with probability 0.92). The pre-registered full-grid M3 (D-040) stays the pass criterion unless you decide otherwise.
- **Censoring that matches the readings.** Exact zeros are censored at the 1% detection limit, while the 58 real readings in (0, 1%] get a normal density, so the two overlap; the same happens between 99.5% and 100%. With change 2, the observation model and the likelihood will use the same thresholds as the world's `measure()`.
- **One mechanistic-share definition** (6c), and unrounded R̂ (change 5).

## Not proposed, and why

- **A soft gate, or a lower bar for keeping gates** (ideas 4–5). No calibration evidence that a gate is needed at 50 points. Adding one now would make version 3 harder to read. Keep for later, tested on simulated worlds first.
- **Removing the decomposition's descriptor slopes.** See change 4.
- **A single solvent descriptor.** See change 1. Your decision.
- **A retry with longer chains when R̂ alone fails** (idea 6). In the case examined the doubled-draw retry did not help (D-061).

## Checks run, or to run

- **GP-EI with BoTorch's standard model** (done, D-073). The old GP-EI fitted a bare Matérn kernel without priors on unscaled inputs, and silently kept failed fits. The new default uses dimension-scaled lengthscale priors on inputs scaled to [0, 1], and counts failed fits. M9 was rerun with it on the real grid and the 12 worlds (logged before it ran). The M9 verdict of version 2 stands as run.

  | GP-EI model | Real grid (median) | Worlds (median) | World / real |
  | --- | --- | --- | --- |
  | Legacy (D-064) | 32.5 | 15 | 0.46 |
  | BoTorch standard (D-073) | 30 | 15 | 0.50 |
  | Random search (either run) | 68 | 20 | 0.30 |

  No fit failed in 650 runs. **The optimiser was not the cause of M9's failure.** GP-EI improves slightly on the real grid, but random search still finds the worlds' best region more than three times faster than the real one. That is the broad-top problem changes 2 and 3 address. EDBO's published runs (18 experiments) remain faster than either of our GP-EI models on the real grid; EDBO used its own features and priors, so the gap is not an error here.
- **One-hot ablation** (done, D-073): see change 6.
- **Dial study, rerun on version 3 worlds** once they exist (D-068). It now reads each batch in its own round, so round offsets and drift act (D-073).
- **P1.9, the extended test, is not run now, for two reasons.** It is built on the reference fit, which did not converge. And it is the one-time test of exactly what change 6 targets, ligand extrapolation. Running it before version 3 is fixed would let test data shape version 3's ligand model, which CLAUDE.md forbids. It runs once, on the final model, after a converged reference fit.

## What version 3 would cost

- Prior predictive check, SBC (100 fits), validation (100 subsamples, about 30 hours on 14 workers), P1.8 (reference fit with the new procedure and the 8 sensitivity variants), M9 and M10: about two days of this computer.
- Everything pre-registered before the first fit: configuration version 3, priors SHA-256, catalogue version 1, commit, seeds; logged in `docs/validation_log.md`.

## Decisions for the PI

1. Change 1, solvent descriptors dielectric and HBA from the Lapkin set: **confirm**, knowing HBA is not β, or choose dielectric alone.
2. Change 2, the noise form: **approve or reject**.
3. Change 3, heavier-tailed ligand effects on the chemical argument alone: **approve or reject**.
4. Change 4, the reference-fit procedure: **approve or reject**.
5. Change 5, bookkeeping: **approve or reject**.
6. Change 6, the ligand description: **approve 6a, 6b and 6c**, or some of them. Also: does the 0.5 floor apply to calibrated core worlds? And **approve the ROBERT-style pipeline**: unsupervised curation over kraken; automatic representatives by principal components (22 at 90% of the variance); a horseshoe selection inside each subsample, with no fixed number, its prior set by the data-requirements study. This exceeds the plan's three candidates per class (Section 4.2).
9. **The data-requirements study**, arms A (real learning curve to 800 points) and B (simulated worlds varying ligands, active descriptors, experiments and noise): **approve, reduce or reject**. Arm B can run before version 3's validation, since it reads no real outcome.
7. Change 7, the protocol corrections: **approve or reject**.
8. P1.9: **decided 27 November: it waits for the final model** (D-074).
