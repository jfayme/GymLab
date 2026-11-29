# Decisions

Choices that EXECUTION_PLAN.md and CLAUDE.md do not cover, or where the PI has overridden them (plan, Section 0). Newest last. Each entry: date, decision, reason, and who made it.

## Phase 0

**D-001 (25 Nov 2026). Commit straight to `main`; no pull requests for the initial build.** The PI's instruction: "a rough initial go, no production code". This overrides "one pull request per task" (CLAUDE.md; plan, Section 13.2). Each task is still one commit, and what would have been the pull-request summary goes in the commit message and the STOP report. *PI.*

**D-002. Third-party data are git-ignored, including `data/raw/` and `data/processed/`.** The plan's layout (Section 3.1) puts read-only copies in `data/raw/`, but CLAUDE.md forbids committing third-party datasets. The repository therefore commits only `data/raw/MANIFEST.sha256` (and data cards in `docs/data_cards/`), and `gymlab.data` rebuilds `data/raw/` from `external/`, checking every checksum. Data-dependent tests skip when the data are absent, so CI runs without them. *Claude Code; simplest option consistent with both rules.*

**D-003. YAML 1.2 booleans in configuration files.** PyYAML follows YAML 1.1, in which `on`, `off`, `yes` and `no` are booleans. Appendix B uses `mode: on` and the key `on:`, so the loader treats only `true` and `false` as booleans. *Claude Code.*

**D-004. Operator names accepted by the schema.** The nine agreed operators (Section 9.2) plus `inner_filter` (Section 8.3). The "volcano operator" named in Section 6.5 is not defined anywhere in the plan, so the schema rejects it until it is defined. *Claude Code; to confirm with the PI when Phase 3 starts.*

**D-005. Operator modes are `off`, `on`, `infer` and `dial`; module modes are `off`, `on` and `infer`.** `dial` encodes the plan's "dial (prior-driven)" placement (Sections 8.3 and 9.2): off in the base world and available through the dials. Modules marked "off (dial only)" in Section 5.3 are configured `off`. *Claude Code.*

**D-006. Fixed conditions carry a value, a unit and a source.** A non-null value without a source fails validation, which enforces P0.3's acceptance ("every fixed value has a source"). A null value marks a fact not yet resolved. *Claude Code.*

**D-007. Descriptor limits are enforced in the schema.** At most three descriptors per component and six per world (Section 4.2, rule 1). *Claude Code.*

**D-008. The `truth()` isolation test also allows `gymlab/worlds/`.** That is where `truth()` is defined, and the measurement model needs it internally. All other packages fail the test if they import or call it (Section 3.3). *Claude Code.*

**D-009. `checks/loading_optimum.py` is kept verbatim.** It is the PI's reference check for finding R10, so ruff excludes it. *Claude Code.*

**D-010. torch comes from the PyTorch CPU wheel index.** Otherwise Linux CI would download several gigabytes of CUDA wheels. The plan's stack is CPU-only (Section 3.2). *Claude Code.*

**D-011. xtb-python is not installed in the main environment** (superseded by D-028: an MLIP replaces xTB). `xtb-python` is not on PyPI; the PyPI packages `xtb` (22.1) and `tblite` (0.8.0) offer no Windows wheel and would need a Fortran toolchain to build (checked 25 Nov 2026 with `uv pip install --dry-run --only-binary :all:`). Phase 0 runs no xTB (the correction is planned, not run). The route for xTB (xtb-python on Linux or Barkla, or the xtb binary driven through morfeus) is decided when the correction is run. *Claude Code; to revisit before P3.6.*

**D-012. PyMC's C backend is unavailable on the Windows development machine** (no g++). Phase 1 should sample through nutpie or NumPyro (both run on JAX; nutpie can also use numba), which the plan already allows (Section 6.5). PyTensor warns about this on import. *Claude Code; flagged for Phase 1.*

**D-013. The toy configuration's specifics are synthetic.** Its component descriptors, ranges, fixed values and the one sign prior are design choices for the generality test (Section 8.5), not chemistry claims. *Claude Code.*

**D-014. The formulation world's process names (`quench`, `decay`, `dec`) are provisional.** The plan defines the T6 rate law but not its process list. P2.2 fixes it. *Claude Code.*

**D-015. openpyxl added (3.1.5).** It is needed to read the kraken SI workbooks and HypBO's `her_data_sc.xlsx`. Adding it changed no existing pin (lock diff checked). *Claude Code.*

**D-016. RDKit pinned to 2025.3.3 because Windows Smart App Control blocks newer wheels.** On the development machine Smart App Control is enforcing. It blocks unsigned native libraries that lack Microsoft cloud reputation (Code Integrity events 3033/3077: "did not meet the Enterprise signing level requirements"). RDKit 2026.9.2, the version first locked, failed in `rdkit.DataStructs.cDataStructs`. Probing PyPI wheels for Python 3.11 on 25 Nov 2026 gave: blocked 2026.9.1, 2026.3.6, 2026.3.1, 2025.9.6, 2025.9.1, 2025.3.5, 2024.9.6; 2025.3.6 loads except 2 of 62 modules (Avalon, FreeSASA); **2025.3.3 loads all 60 compiled modules** with numpy 2.4.6. Reputation is per file, so it can change in either direction, and `checks/native_imports.py` and `tests/test_environment.py` re-check it. The pin was made in Phase 0 before any RDKit result was used, and only RDKit changed in the lock. jaxlib also has two blocked modules (`_pathways`, `_mlirGPUPasses`), neither used on CPU; a jitted, vmapped Kvaerno5 solve in float64 runs. Linux (CI, Barkla) is unaffected. *Claude Code, at the PI's request to fix RDKit.*

**D-017. No outcome statistics on test-tier data in Phase 0.** The Shields extended set (256 runs) is the final test, used once (plan, Section 6.6). Phase 0 records its structure (ligands, design coverage, missing values) but computes no yield statistics on it, so nothing about its outcomes can influence descriptor or structure choices. The same applies to the HypBO test split once it is drawn. *Claude Code.*

**D-018. External clones are checked out without line-ending conversion.** Git on the development machine had `core.autocrlf=true`, which rewrote LF to CRLF in the working tree and changed the files' SHA-256. Each clone now has `core.autocrlf=false` and was re-checked out. `gymlab.data.raw` also refuses any file whose working-tree bytes differ from the committed blob. *Claude Code.*

**D-019. The SC row with a negative NaOH amount is dropped, not set to zero.** It is SC row 3 (`her_data_sc.xlsx` row 2; combined-file index 679), NaOH = −0.08 mL. The amounts are gravimetric measurements, so a negative value is a measurement artefact whose true amount is unknown. Zero would be a guess; dropping one SC row costs nothing, because SC is a secondary batch (plan, Section 8.3). Applied when the processed data are built (P2.2). *Claude Code; the plan asks to "fix or drop, and record which".*

**D-020. Shields catalyst loading is recorded as 4.5 mol% Pd atoms.** The paper gives 2.25 mol% of the dimer [Pd(allyl)Cl]₂. The engine's C(0) counts Pd centres, so C(0)/S(0) = 0.045. Two Shields facts are *derived* from stated amounts, not stated directly, and the configuration says so: 2 equiv. imidazole, and that `Concentration` is the aryl-bromide concentration. *Claude Code.*

**D-021. kraken-derived tables are not committed.** The kraken data carry no stated licence (docs/data_cards/kraken.md), and CLAUDE.md forbids committing third-party datasets. `gymlab.descriptors.build` regenerates the phosphine class into the git-ignored `data/processed/descriptors/` and records its SHA-256 in the catalogue report. What is committed is code, the Shields-ligand → kraken-ID map and aggregate scaling statistics. *Claude Code.*

**D-022. Catalogue v0 scope and methods.**
- Phosphines: all 1,558 kraken DFT ligands (DFT-level descriptors; the cone angle at xTB level from the Ni(CO)₃ conformers, as kraken recommends).
- Solvents: 27. Anionic bases: 13 conjugate acids with aqueous pKa. Cations: 8, with Shannon radii.
- Anion size is a computed van der Waals volume: RDKit, seeded ETKDGv3, then MMFF94, or UFF where MMFF lacks parameters (carbonate). One method for every anion (Section 4.2, rule 5).
- Scaling needs at least 8 entries in a class, so the dye and salt classes are not scaled. Their values are constants for the latent models, not standardised descriptors.
- Tabulated values come mostly from secondary compilations (PI decision: verified web sources), each flagged `secondary`.

*Claude Code.*

**D-023. Configurations name their catalogue version** (`catalogue: v0`; Section 4.3), so the configuration hash changes if descriptor meanings change. The Shields base descriptor `anion_size` (Appendix B) is named `anion_volume`, after the computed quantity. *Claude Code.*

**D-024. Shields ligand electronic descriptor: Vmin, not HOMO** (Appendix B lists `homo` as provisional). Vmin is localised on the P lone pair, and over the 12 Shields ligands it is less correlated with `vbur_min` (−0.49 against +0.64). Four coefficients are signed (`vbur_min`, `anion_volume`, `cation_radius`, `dielectric`), plus the gate direction; the rest are unsigned. Reasons: docs/descriptor_note_shields.md. *Claude Code; PI to review at STOP 0.*

**D-025. Exposure to published results is disclosed in both descriptor notes.** While resolving facts from the papers, Claude Code saw published outcome statements: a top-condition remark in the Shields SI (Fig. S52), and Burger et al.'s best formulation and selected components. The notes say so and leave unsigned any effect that only the published outcome would motivate. *Claude Code.*

**D-026. HypBO BB test tier: 70 rows (10.3%), stratified by campaign fifth × control/search row, seed 20261125.** The plan asks for "a stratified 10% of BB set aside at the start" without naming the strata. BB is one sequential campaign (random first batch, then optimised batches) with interleaved baseline controls. Stratifying by position in the campaign and by row type spreads the test set across the search, and it needs no H₂ values. The split was drawn before any outcome summary, and the audit excludes it. Indices: `data/splits/hypbo_bb_test.json` (row positions only, committed). The Phase 1 DataGuard must load this file. *Claude Code; PI to confirm.*

**D-027. M6 is not used for the formulation world.** The BB zero share is 0.5% (3 of 607 calibration and validation rows), below the 5% threshold in Section 8.3. This applies the plan's own rule to a marginal count (P0.6). *Claude Code.*

## After the STOP 0 draft (PI request, 25 Nov 2026)

**D-028. An MLIP replaces xTB for computed ligand descriptors** (plan, Section 3.5; supersedes D-011).
- **Model:** MACE-POLAR-1-L (Batatia et al., arXiv:2602.19411; OMol25, ωB97M-V; atomic charges as output).
- **Pipeline:** the conformer search is ported from the PI's bo_attention_smc (`core/conformer.py`) and cage_prediction (`conformer.py`, `mlip.py`): RDKit ETKDGv3, MMFF/UFF, Butina clustering, MLIP BFGS relaxation, deduplication. The steric descriptors follow kraken's DFT workflow, ported from its MIT-licensed code (`PL_dft_library_201027.py`): dummy Pd at 2.28 Å, then morfeus buried volume and Sterimol with kraken's settings. A cone angle about the dummy is added.
- **Electronics (PI decision):** "MLIP only; not all descriptors are needed". Vmin and HOMO have no MLIP counterpart, so a world whose ligands include any outside kraken cannot use them. The MACE-POLAR-1 charge on P is tested as a stand-in for kraken's NBO charge.
- **Correction:** every MLIP descriptor is corrected to kraken by the linear-map-and-R² ≥ 0.8 rule of Section 3.5, on stratified kraken ligands (`gymlab.descriptors.mlip_correction`). The Shields world is unaffected: all its ligands are in kraken, and it keeps `vmin`.
- **UMA** is not in the main environment. fairchem-core needs torch 2.13 and e3nn 0.6, which conflict with MACE's e3nn 0.4.4, and its weights are gated. The PI's cage benchmark also put it behind MACE-POLAR-1-L on crystal relaxations (mean scaled error 1.5–1.6 against 0.61).
- **Licence:** the MACE-POLAR-1 weights are under the ASL (Academic Software Licence), which limits commercial use. This must be cleared before any release that ships MLIP-derived values.

*PI request; Claude Code.*

**D-029. torch uses the CUDA 13.2 build on Windows and the CPU build on Linux, at the same version (2.15.0).** The MLIP runs on the workstation's RTX 5090. The cu130 index has no torch 2.15.0 wheel for Windows (it stops at 2.14.1), while cu132 has one. uv now resolves only for the two supported platforms, Windows x86-64 and Linux x86-64 (`[tool.uv] environments`). `mace-torch[polar]` 0.3.17 was added. No existing pin changed except torch's build tag on Windows (lock diff checked). Smart App Control blocks nothing in the new CUDA build (`checks/native_imports.py`). *PI decision.*

**D-030. Exception to "never unpickle third-party models": MLIP foundation weights.** MACE model files are torch pickles. mace-torch loads them with `weights_only=False` and sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` for the whole process when imported. Such weights cannot be refitted from a recipe (OMol25 has 100 million structures), and the PI asked for this model.

Mitigations:
- `gymlab.descriptors.mlip` checks the SHA-256 of the checkpoint against the official release digests (github.com/ACEsuit/mace-foundations, release `mace_polar_1`, from the GitHub API) **before** loading it, and refuses any other file.
- MACE is imported only by the descriptor pipeline, never by the evaluator, the episode runner or the viewer, because of the process-wide environment variable.

The rule stands for everything else: the HypBO emulator and the Burés–Larrosa training set stay unloaded. *PI request; Claude Code.*

## Phase 1

**D-031 (25 Nov 2026). STOP 0 signed off: Phase 1 starts.** The PI instructed "start building phase 1". The STOP 0 open questions (reports/stop0_summary.md, Sections 2 and 5) keep their recorded defaults until the PI answers them: D-019, D-024, D-026, both solvent descriptors with `kt_beta` unsigned, and the HER pH sign signed. *PI.*

**D-032. Engine design choices (P1.1).**
- **Summit cases are library networks** (`gymlab/kinetics/library/summit_*.yaml`), not `configs/chemistry/summit_*.yaml`: they are engine cross-checks, not GymLab worlds, so they have no card or measurement model.
- **The cross-check keeps Summit's 273.71 K offset**, so it tests the compiler and solver rather than a unit change.
- **Summit's own numbers are not fully converged.** `solve_ivp` defaults (RK45, rtol 1e-3, atol 1e-6, with clipping of near-zero reactants) are up to 11% off on a nearly consumed SnAr intermediate (para at 1.5e-6 M). The acceptance is therefore stated twice: every product within 1e-4 of a converged reference (LSODA, rtol 1e-11), and within 1% of Summit's output wherever that output exceeds 100 × atol = 1e-4 M. All 5 MIT cases and SnAr pass.
- **Reaction orders may differ from stoichiometry** (species "modifiers": a catalyst at half order, not consumed), which empirical rate laws need. Reversible steps must be elementary, so that the detailed-balance check is meaningful.
- **T6 network convention:** I_abs,PC = k_abs·[PC], and Φ_q = ½ (two electrons per H₂).
- **In the QSS balance model** (`modules.py`), deactivation acts on the total active catalyst. In the elementary T1 network it acts on free catalyst. The two agree in the S ≪ K_S regime the plan calibrates in. Inhibition constants are stored as inverses, so 0 means "off".
- **Section 5.6, test 2 runs at K_S/S ≥ 5,000.** The plan's own example at K_S/S = 500 differs by 2e-3, above the 1e-3 tolerance. A separate test reproduces that example's two numbers (0.01376 and 0.01379) exactly.

*Claude Code.*

**D-033. Kvaerno5 stages are solved by full Newton iteration, and the first step is chosen automatically.** The plan fixes Kvaerno5 + PID (Section 5.5) but not the root finder. diffrax's default chord iteration (`VeryChord`), started from a fixed dt0 = 1e-6, stalled in endless step rejections on a mild case (product inhibition at 0.1 mol% catalyst: 99,974 of 100,000 steps rejected). The Hypothesis mass-balance test found it. With `optimistix.Newton` (rtol 1e-8, atol 1e-12, in scaled units) and an automatic dt0, the same case takes 7 steps, 400 random parameter sets all pass, and the 1,728-design benchmark runs in 2.2 s instead of 5.2 s. The Hypothesis tests are now derandomised (seeded), as CLAUDE.md requires.

**Process note.** Commit c62b9f7 (P1.2) went in with this test failing: a `pytest | tail` pipe hid pytest's exit status from the `&&` chain. Commit gates now check pytest's own exit status. *Claude Code.*

**D-034. Prior predictive check (P1.4): one prior changed, and "span" made operational.**
- **"Yields span most of 0–100%"** (Section 6.4) is tested as: pooled 1st percentile ≤ 5% and pooled 99th percentile ≥ 90%. The shares are pooled over draws and designs, and the 10–90% range over draws is reported.
- **Appendix A's starting priors failed** the "≤ 5% of designs above 99%" requirement: 11.0% (300 draws). Diagnosis: in the near-quantitative designs, selectivity k_cat/(k_cat + k_side) ≈ 0.999, although the α prior makes α_side − α_cat < −4.6 rare (1.3%). The extreme selectivities came from independent turnover and side slopes over six descriptors.
- **Change:** β_side ~ Normal(β_cat, 0.375). The side reaction runs through the same intermediate as turnover (Section 5.1), so a descriptor should shift selectivity by about half as much as it shifts activity. This extends Appendix A's own relative α_side to the slopes.
- **Alternatives:** random effects shared by both pathways help little on their own (10.3%) and would depart from Section 6.3, so they were not adopted. Narrowing all slopes (β sd 0.5) was not enough (7.8%).
- **Result:** PASS, 500 draws: 14.8% zero-like, span 0–100%, 4.61% above 99%. The margin on the last requirement is small.
- **Data:** the change was judged by the prior predictive alone. No calibration or validation data were used, and the real data's share of high yields (seen in the P0.6 audit) was not targeted.

*Claude Code; PI to review.*

**D-035. The toy configuration's T2 model (P1.4–P1.5).**
- **Range factors become five levels.** The toy configuration gives catalyst loading, time and temperature as ranges, but the candidate pool needs discrete levels. Each range is split into five levels: geometric for time (0.5–24 h) and loading (0.5–5 mol%), whose effects are multiplicative, and linear for temperature. The pool has 6 × 5 × 5³ = 3,750 designs.
- **Concentration is optional.** A configuration without a concentration factor runs at c_ref, and the priors file says `order: none`, so the model has no order terms.
- **The T2 cycle uses the explicit Tsit5 solver, not Kvaerno5.** Section 5.5 fixes Kvaerno5 for the engine. Inside NUTS, every leapfrog step needs a gradient of the ODE solve over all calibration rows. The T2 cycle with activation and deactivation is not stiff over the prior range. Tsit5 agrees with Kvaerno5 to about 4e-8 M (`tests/test_kinetics.py`), and its gradient is about 12 times cheaper (13 ms against 545 ms per gradient for 50 rows). The world's truth and the PyMC model call the same JAX function (`kinetics.modules.t2_yield`), so they cannot drift apart. Kvaerno5 stays the engine default, and every compiled network uses it.
- **The toy's descriptors are seeded synthetic standard-normal values** (seed 20261125), because the toy has no catalogue entries. They are labelled synthetic.

*Claude Code.*

**D-036. NUTS fit acceptance in the SBC (P1.5): four changes to the priors and the sampler.** The first Shields SBC, with Appendix A's priors and target_accept 0.9, accepted only 29 of 100 fits: 69 had divergences, 8 had R̂ > 1.01 and 20 had ESS < 400 (median fit time 134 s). Rejected fits cannot be used, so the SBC was rerun after these changes. The first run's results are archived as `data/processed/sbc/shields_direct_arylation_ncal50_v1_appendixA.jsonl`, not deleted.
1. **The noise scales are log-normal, not half-normal.** Appendix A has σ_abs ~ HalfNormal(3) and σ_rel ~ HalfNormal(0.1). Their mass near zero makes a funnel with the near-zero yields, and the divergences were concentrated there. An analytical method with zero error is not physical. The new priors are σ_abs ~ LogNormal(ln 1.5, 0.7) and σ_rel ~ LogNormal(ln 0.05, 0.7): centred on 1.5% absolute and 5% relative, within a factor of two either way at one standard deviation.
2. **The gate width floor is 0.1 IQR, not 0.05.** A switch narrower than 0.1 IQR is implausible under Section 9.2. A very sharp logistic gate also has gradients that vanish everywhere except at the threshold.
3. **Deactivation slopes are restricted to ligand descriptors** (`process_descriptors: dec: [ligand.vbur_min, ligand.vmin]`). The base and solvent slopes on k_dec mixed badly: with yield only, deactivation is identified mainly through its interplay with turnover. Catalyst decomposition is a property of the Pd–ligand complex, so the restriction is a mechanistic choice, not a fit to data. The toy restricts its activation and deactivation slopes to the catalyst descriptors in the same way.
4. **target_accept is 0.99**, after the plan's 0.9 and the 0.95 that Section 6.5 allows. A probe on three of the worst simulations (sims 9, 25 and 55) gave 2 and 7 divergences at 0.95 for sims 9 and 25, and none at 0.99. Sim 55 then failed only on tail ESS (266). A fit that fails only on ESS is therefore rerun once with twice the draws ("raise if effective sample size is short", Section 6.5). The record says so (`retried`).

The toy turnover prior was also raised from α_cat = 0.69 to 2.2 (TOF about 9 h⁻¹ at the design centre), because its prior predictive failed the span requirement (99th percentile 88%). The toy priors are synthetic (D-013). None of these changes used calibration, validation or test data. They were judged on simulated data and the prior predictive check only. *Claude Code; PI to review.*

**D-037. A failed T2 solve inside NUTS is a rejected proposal, not a crash.** The first toy SBC fit stopped with "maximum number of solver steps reached". NUTS warm-up proposes rate constants far outside the prior, such as k_dec ≈ 2 × 10⁴ h⁻¹, where the catalyst lifecycle is stiff and the explicit Tsit5 solver (D-035) runs out of its 10,000 steps.

Handling:
- With `SolverSettings(nan_on_failure=True)`, used only by `kinetics.modules.t2_yield`, such a design returns NaN. The log density is then not finite, and NumPyro treats the step as divergent and rejects it, as for any numerical failure.
- In warm-up this is harmless. In kept draws it counts as a divergence, so the fit is rejected under Section 6.5 rather than silently accepted.
- The world's truth uses `t2_yield_checked`, which re-solves failed designs with Kvaerno5 and raises if that also fails. A world never returns NaN.
- The prior predictive raises on any non-finite yield.

Every other solve still raises on failure. *Claude Code.*

**D-038. Structural candidates in closed form, and the selection procedure (P1.6).** Section 6.5 compares modules set to `infer`, matching pairs and the template choice inside each calibration subsample. For Shields every candidate keeps a closed form, so NUTS never needs the ODE (`kinetics.reduced.structured_yield`, shared by the PyMC model and the worlds):
- **Product inhibition** (S ≪ K_S): the rate is k′S/(1 + P/K_P), with P = f(S0 − S), because both pathways share the intermediate. With κ = f·S0/K_P, the conversion solves (1 + κ) ln s + κ(1 − s) = −τ. Newton's method from the uninhibited solution rises monotonically to the root (h is concave, h′ ≥ 1). Gradients come from one final Newton step (implicit function theorem). Prior: ln(S0/K_P) at c_ref ~ Normal(0, 1.5).
- **Off-cycle reservoir** (base): Φ = 1 + exp(α_off + β_off·z_base)·c/c_ref divides every catalytic rate and κ, as the QSS model's Φ does. Priors: α_off ~ Normal(−1, 1.5), β_off ~ Normal(0, 0.75).
- **Matching**: γ terms z_m·z_n on ln k′_cat for every descriptor pair across the two components (4 terms per pair), under Appendix A's regularised horseshoe. Settings: p₀ = 1, pseudo-σ = 1 on the ln k scale, slab scale 1 (the |γ| ≤ 1 plausibility bound of Section 9.2) and slab df 4.
- **Template T2** (closed form, partner in excess b = B0/S0 = 2): 1 − s = (1 − b·q)/(1 − q) with q = e^{−(b−1)τ/b}/b. The order priors of cat and side shift by +1, because k′ then carries B0 ∝ c.
- Tests check each closed form against the ODE (`t1_cycle_rhs`, `t2_cycle_rhs`) in the regime it assumes, and the PyMC graph against the JAX world for every structure (to 1e-8).
- **Procedure:** every candidate is compared with the base model. If several pass, the model with all of them must also beat the best single addition, or the best single addition is kept. T2 and product inhibition exclude each other, and the larger Δelpd wins.

*Claude Code.*

**D-039. PSIS-LOO is unreliable at n_cal = 50; cross-validation folds are cheaper fits.**
- **Diagnosis.** In a probe on simulated Shields data (n_cal = 50), 40% of the base model's points had Pareto k > 0.7. The model has about 100 parameters, including 48 ligand × base effects, so many points are highly influential.
- **Integrated PSIS-LOO.** For each row that is alone in its ligand × base cell, the pair effect is integrated out of that row's likelihood over its prior (Gauss–Hermite, 24 nodes; Vehtari et al. 2016). This is exact for singletons, because the effect touches no other row. It lowered the share of bad points to 30%: still above the 10% limit.
- **10-fold cross-validation as the plan requires.** The same seeded folds are used for every model. To keep 100 subsamples affordable, fold fits are for scoring only: 4 chains, 500 tuning and 500 kept draws, target_accept 0.99. A fold fit with any divergence or R̂ > 1.05 fails; the effective-sample-size rule is not applied to fold fits. The full-fit R̂ ≤ 1.01, required of every parameter in all 10 folds at 500 draws, would fail by chance often enough to bias selection towards the base model. A model with a failed fold, or whose full fit is rejected, is not kept. If the base model's folds fail, every candidate is rejected and the base model stays.
- **T2 is not a per-subsample candidate.** The Shields configuration fixes T1, not `infer`. T2 is compared once, in the P1.8 sensitivity analysis (priors file `template_T2: compare: false` by default).
- **Memory.** Each fit compiles a new JAX program, and the SBC workers grew to about 5 GB. Fits now clear JAX's caches, and pool workers are recycled after each task.

*Claude Code; PI to review.*

**D-040. Validation conventions not fixed by Section 7.**
- **M2 and M3** use the full grid, as their definitions say. T is the measured top 5% of all 1,728 points with ties; T̂ and the predicted best come from posterior-mean predictions over the full grid, calibration points included.
- **M5 and M6** use the predictive distribution of the reported value: each posterior draw's noise, then censoring. A draw below ℓ is reported as 0; one above 100 is reported as 100.
- **M7** level means are marginal means over the full grid, measured and predicted.
- **M8.** "Better" uses medians over subsamples. M1, M2 and M6 are better when higher. M3 is compared by the share of subsamples with the predicted best in the measured top 5%. M5 is better when the median coverage is closer to the nominal 0.90.
- **GP baselines** are scikit-learn GPs: Matérn 5/2 ARD times a constant, plus white noise, outcomes normalised, five seeded restarts. The predictive is Normal and censored as the measurements are.
- **Pass levels** apply to the 60 n_cal = 50 fits, random and space-filling pooled. n_cal = 25 and 100 form the learning curve.

*Claude Code; PI to review.*

## Phase 2

**D-041. The formulation scale prior is centred on the published baseline, not on the BB median.** Appendix A gives "scale A: LogNormal(ln(median BB target), 1)". The BB targets are the calibration and validation tiers of this world, so a prior centred on their median would put validation outcomes into a prior, which CLAUDE.md forbids. The scale is instead centred on the H₂ evolved by the baseline formulation in the literature: 3.36 ± 0.30 µmol for 5 mg P10 with L-cysteine (Burger et al. 2020, PDF p. 3), with log sd 1. The baseline's CV (9%) centres σ_rel. Every other centre in `configs/priors/her_photocatalysis.yaml` comes from the literature or from the design's inputs. The donor saturation constant uses the median cysteine amount over BB **inputs** (0.29 M), as Appendix A says. *Claude Code; PI to review.*

**D-042. The active donor is the macroscopic fraction of cysteine past its second deprotonation.** The thiol and ammonium deprotonations of cysteine are microscopically coupled (Coates, Marsden and Rigg 1969), so no macroscopic species is pure thiolate. The base world takes the fraction that has lost two or more protons as the thiolate-bearing donor. A micro-constant treatment is a refinement for later. Its effect lies within the pKa prior widths (docs/notes_phase2_acid_base.md).

The protonated thiol also donates, with relative activity ω: Q_eff = C_cys · (ω · (1 − α_≥2) + α_≥2), with ω ~ LogNormal(ln 0.2, 1). With the thiolate alone, going from the baseline's pH (about 5, thiolate fraction about 6 × 10⁻⁴) to pH > 10 would raise H₂ by about 2,000 times. Burger et al. report about six times the baseline activity at best (PDF p. 1, abstract: "six times more active"; PDF p. 4: "21.05 µmol h−1, which was six times higher than the starting conditions"). This plausibility argument uses the paper's statement, not the data. *Claude Code; PI to review.*

**D-043. Formulation model: pairwise terms on range-scaled amounts, and an adapted prior predictive check.**
- **Scaling.** Pairwise interactions act on x = amount / upper bound ∈ [0, 1] (P10 5 mg, liquids 5 mL: HypBO's search bounds), not on z-scores. Most amounts are zero in most rows, so z-scores of a present component reach about 4, and z_i·z_j about 16 multiplied every θ. The first prior predictive run put the median best design at 35 times the baseline. With range scaling, an interaction acts only where both components are present, and each pair's effect is bounded near e^θ.
- **Adapted criteria (Section 6.4 is written for yields in %).** Over BB **inputs** only, from the literature:
  1. the median over draws of (best design ÷ baseline) lies in [2, 20]. Burger et al. found six times the baseline after a 688-experiment search (PDF p. 4), and the best design in the space may exceed what the search found;
  2. at most 5% of designs exceed 30 times the baseline;
  3. at most 60% of designs fall below the detection limit ℓ.
  These criteria were written after the first run exposed the scaling flaw, and they are anchored in the paper's statements, not in BB outcomes.

*Claude Code; PI to review.*

**D-044 (26 Nov 2026). Reading validation version 1 at 66 of 100 subsamples; a report fix; a selection finding.**
- **Reading the partial run.** The PI allowed it. All 60 n_cal = 50 subsamples, to which the pass levels apply, were complete. They were the first 60 in the planned order, so stopping did not choose which ones finished. The code and priors were frozen and logged before the run. The result counts as validation version 1. Any later change is version 2 and must be justified by the failure protocol or by calibration-side evidence, never by these scores.
- **Report fix.** M8 compared the grey box on its 48 accepted fits with the GPs on all 60 subsamples. It now compares every model on the same 48. This is a reporting bug, not a model change: the GPs score lower on the paired set, and the verdict is unchanged.
- **Finding: structure selection was degenerate in 27 of 52 subsamples.** In those, the base model's 10-fold fits failed the fold check (divergences or R̂ > 1.05), so every candidate was rejected and the base model stayed by default. Where the rule did run (15–21 subsamples per candidate), no candidate came close: the largest Δelpd was +3.05 against the threshold of 4, and the medians were −0.5 to +0.5. Base is therefore supported, but not established in every subsample. A version 2 would make fold fits that fail be refitted, not counted as failures. This finding comes from fit diagnostics on calibration rows, not from validation scores.
- **Rejected fits.** 12 of 60 at n_cal = 50 (20%), mostly ESS 150–370 at R̂ ≈ 1.02, against 7% in the SBC. On the GP baselines, scored on every subsample, the rejected subsamples are easier, not harder (M1 0.72 against 0.50). Excluding them does not flatter the grey box.

*Claude Code; PI to review.*

**D-045 (26 Nov 2026). P1.11 and P1.12 are back in Phase 1.** The PI asked for the two "should" tasks to be done in Phase 1, not deferred (they had been deferred under the plan's Section 14.2 priorities). Preparation so far:
- The Olympus data are copied with checksums: the Perera Suzuki grid with its DFT descriptors, Buchwald–Hartwig case "a" and the four Reizman cases (`docs/data_cards/olympus.md`).
- Two points are known before any configuration is written. Neither full grid varies temperature or concentration. Reizman's ligands are anonymised.
- For P1.12, the lifecycle modules get closed forms in the reduced model, so comparing them needs no ODE inside NUTS: activation alone gives Λ = (k_act/(k_act − k_dec))·[(1 − e^{−k_dec t})/k_dec − (1 − e^{−k_act t})/k_act]; second-order deactivation alone gives Λ = ln(1 + k_dec2·C0·(1 − e^{−k_dec t})/k_dec)/(k_dec2·C0). The toy SBC showed that an ODE inside NUTS costs about 18 h per fit.

*PI decision; Claude Code.*

**D-046 (26 Nov 2026). The GymLab website: public, on Railway, built from GitHub.** The PI asked for a website and web interface deployed on Railway, modelled on `note_gatherer`, with all four parts (project dashboard, world viewer, episode console with agent API, results explorer). The PI chose **fully public** access, and Railway building from GitHub on every push to `main`. Design:
- **Stack** (as `note_gatherer`): Flask, Jinja, plain CSS, server-side SVG charts, no build step and nothing loaded from a CDN. One gunicorn worker with four threads. `/health` for Railway. SQLite for episodes under `$GYMLAB_DATA` (a Railway volume keeps them across deploys).
- **Dependencies:** a new `web` dependency group (Flask, gunicorn, Markdown). The lock gained 7 packages and changed none. The image installs only `requirements-web.txt` (pinned to the lock): no PyMC, PyTorch, MACE or RDKit. A clean environment with only those packages passes the website tests.
- **What a public site may show:** repository files (reports, decisions, validation log, the build guide) and derived results exported locally to `reports/data/` (per-subsample metrics, SBC summaries; no measured yield). Raw data, fits and posteriors never enter the image. The viewer shows three fixed prior worlds.
- **Truth isolation:** episode worlds are prior draws with a random seed (at least 10⁶) stored server-side and never returned. The showcase worlds use seeds 1–3, so the viewer cannot reveal an episode's world. Only the evaluator (`evaluator/finding.py`) reads the truth, to score a finished episode (regret on true values, top-1% hits).
- **Public safety:** a 64 KB request limit and per-address rate limits on episodes, rounds and viewer builds; security headers (no sniffing, same-origin framing, a content security policy that opens inline scripts only on the viewer page, which inlines Three.js).
- **Episode runner v0** (Section 11.1): enforces batch size, budget and allowed levels; stores claims (Appendix C) per round; scores Finding only. The other scores need the Phase 3 evaluator.

*PI decision (scope, access, deployment); Claude Code (design).*

**D-047 (26 Nov 2026). Signs and activity cliffs made universal: data-proposed gates on any descriptor; signs optional.** The PI pointed out that four hard-signed slopes and a gate hard-wired to `ligand.vbur_min` are specific to the Shields reaction, and asked whether signs and gates could come from the ~50 calibration points (Sigman-style threshold analysis).
- **Signs.** The machinery is general: any configuration may sign any slope, or none. The four Shields signs come from one descriptor note. Reading a sign from the 50 points and then fixing it in the prior would use the data twice: the posterior would be overconfident, and the SBC would show it. The coherent way to "probe the sign from the data" is the unsigned prior Normal(0, σ), already used for every unsigned slope; the posterior gives P(β > 0). Universal default: no hard signs, only literature-backed ones where the configuration states them. A new P1.8 sensitivity variant, `unsigned`, fits the same subsamples with every slope unsigned, to show what the Shields signs change.
- **Gates.** The model already placed a gate on whatever descriptor the configuration named; only Shields' configuration hard-wires `vbur_min`, from the Sigman %Vbur(min) threshold argument for phosphine ligation. New: `threshold: {mode: infer, on: auto, sign: open}`. An activity-cliff screen (`calibrate/threshold_screen.py`) then proposes gates from the calibration rows, following the Sigman group's single-parameter threshold analysis (github.com/SigmanGroup/threshold, MIT, commit 5bc6d2b; Newman-Stonebraker et al., *Science* 374, 301 (2021); Haas, Kalyani and Sigman, *Sci. Adv.* 11, eadt3013 (2025), pp. 3–4, Fig. 2B):
  - A run is active if its yield reaches an absolute y-cut. The default is 10%, as in the review's Ni Suzuki example. A chemistry may set its own under `structure: gate_screen: y_cut` in its priors file. The review lets the user define the y-cut from a natural split, a mechanistic hypothesis or utility.
  - For each descriptor, the split is the threshold tool's: a one-node decision tree with class weights {inactive 1, active 20}, which gives "the most robust (exhibiting nearly no false negatives)" threshold (Sci. Adv. p. 3). It is reported with accuracy, F1, MCC and recall, as the tool reports them.
  - Added for 50 points and many descriptors: a permutation test on MCC. Descriptor values are permuted **among levels**, so runs that share a level stay together, and the null takes the maximum over all screened descriptors (family-wise control at 0.05). Only components with at least 8 levels are screened. Shields' bases and solvents (4 levels) are not: a threshold there is a split of a handful of points, indistinguishable from random effects.
  - At most two gates are nominated, on different components. They multiply (AND logic), as the Ullmann decision tree of Samha et al., *Sci. Adv.* 10, eadn3478 (2024), combines thresholds on ligand, amine and aryl bromide. Two gates fit the review's guide of about 8–10 data points per parameter at n_cal = 50 (Sci. Adv. p. 8).
  - Each nomination is a structure candidate (`extra_gates`), with θ's prior centred on the screen's cut (sd 0.5 z), and the Section 6.5 rule decides. The configuration's literature gate keeps its parameter names (`gate_theta`, `gate_width`), so version 1's posteriors still load. Screened gates add `gate_theta_1`, `gate_width_1` and so on.
- **Nested cross-validation.** The screen is **re-run inside every cross-validation training fold**. A threshold chosen on all calibration rows has seen each fold's held-out rows and would make the gate look better than it is. A fully free Bayesian gate search over all descriptors was not adopted: threshold posteriors are multimodal, and the SBC already needed D-036 to pass.
- **Worlds.** Generated worlds can carry gates on any descriptor through the threshold operator as an invented layer (Section 9.2, Phase 3), so agents meet cliffs the calibration data do not have.
- **Check on version 1.** A cliff statistic is added to M10: the share of neighbouring designs whose yields differ by at least 30 points. Real grid 0.228; sampled worlds, measured once, 0.243 (10–90%: 0.17–0.26); noise-free 0.218. Version 1 reproduces the real grid's cliff frequency.
- **Not yet applied to Shields.** The configuration keeps `threshold: on` and its four signs. Version 1 was validated with them. Switching to `infer` and unsigned is a model version 2 and needs revalidation. Proposal: run the `unsigned` sensitivity variant first. If no metric moves, adopt unsigned with gate `infer` as version 2.

- **Revision of the version 2 proposal (same day).** The proposal above ("if no metric moves, adopt") makes the choice of model depend on validation scores, which Section 7 and CLAUDE.md forbid. It is withdrawn. The options are now: (a) keep version 1; (b) decide on principle, before any score is seen, that version 2 is sign-free with the gate set to `infer`, and validate it once as validation version 2, with version 1's result still reported; (c) run the `unsigned` variant in P1.8 as a sensitivity result only, never as a decision rule. Recommendation: (b), with (c) run anyway.

*PI request; Claude Code (design); PI to review the version 2 proposal.*

**D-048 (26 Nov 2026). A sparsity dial: how skewed the yield landscape is towards low yields.** The PI proposed a dial for the yield distribution (how far it is skewed to the left). Assessment: worth having. The review calls the data distribution one of the main determinants of what a model can learn, and real screening sets range from well distributed to heavily skewed (Haas, Kalyani and Sigman, *Sci. Adv.* 11, eadt3013 (2025), p. 2, Fig. 1B). For an agent, a sparse landscape is a different task: most experiments return almost nothing, and the agent must explore with little signal. The plan's four dials (Section 9.1: noise, roughness, alignment, hidden phenomenon) do not control this. Implemented in `worlds/dials.py`, ahead of Phase 3 because it needed no long run:
- **What it changes.** The dial acts on the chemistry, not on the reported numbers. The design-dependent part u of ln k′_cat (descriptor slopes, matching terms, per-level and per-pair effects) is stretched about the fastest catalyst system: ln k′_cat → α + u_max + s·(u − u_max), with s ≥ 1. Catalysts then differ more, as in sparse real screens. No rate rises anywhere, so no yield rises, and the inactive share (true yield < 10%, the Sigman y-cut used in D-047) grows monotonically with s. Temperature and concentration effects, the side and deactivation processes and the gates are untouched, so activation energies stay physical.
- **Mapping.** Dial d ∈ [0, 1] sets a target inactive share, base + d·(0.9 − base), relative to the calibrated world. s comes from bisection, capped at 4. At d = 0 the world is the calibrated draw (same parameters, same world identity). The dial is part of the world identity (Section 3.3).
- **Rejected alternatives.**
  - *A transform of the reported yields* (for example a power law on y). It keeps every ranking, so the landscape an agent explores is unchanged in all but scale, and it breaks the link between yields and rates.
  - *Stretching about the yield optimum's catalyst system.* That keeps y* exactly, but systems faster than the optimum gain activity. On ten prior worlds at d = 1 the optimum moved and rose (59 to 85, 68 to 100), the share stopped being monotone in s, and the target share was missed in 7 of 10.
- **Cost, measured on ten prior worlds with the real descriptors.**
  - At d = 1 the target share of 0.9 was reached in 8 of 10; the other two stopped at the cap with 0.87 and 0.83.
  - The fastest system is not always the best-yielding one: a side reaction or the gate can compete there. y* fell from 59 to 37 and from 78 to 47 in two worlds, by 1 to 13 points in five, and not at all in three. y* is recomputed for the dialled world, so regret stays fair, but in those worlds the dial also lowers the prize.
  - Building a dialled world takes about 0.1 s; the website caches episode worlds.
- **Where it is exposed.** `make_world(..., dials={"sparsity": d})` and `prior_world(..., dials=...)`. The episode API accepts `"dials": {"sparsity": d}`: unknown names and values outside [0, 1] are refused. The play page offers off, moderate (0.5) and strong (1). The dial is stored with the episode and returned in its public record; it is not shown on the experiment card.
- **Still to do.** Section 9.5's range check (random search, GP-EI and the correct-structure agent at d = 0, 0.25, 0.5, 0.75, 1) applies to this dial too, in Phase 3 (P3.5). Until then, the range is provisional.

- **Correction (same day).** The first version of this entry miscounted two results: y* fell by 1 to 13 points in five worlds and not at all in three (not "under 15 points in three, not at all in five"), and the optimum-anchored variant missed the target in 7 of 10 worlds (not 8). Neither changes the choice.

*PI proposal; Claude Code (assessment and design); PI to review.*

**D-049 (26 Nov 2026). ROBERT and the Sigman group's repositories: what GymLab takes from them.** The PI asked for an objective assessment of ROBERT (github.com/jvalegre/robert) and of three Sigman group repositories, and for the useful ones to be added to `external/`. All four are cloned read-only into `external/` (commits and licences in `docs/data_cards/sources.md`). No code is imported from them.
- **Already used.** The activity-cliff screen (D-047) follows the threshold tool (`external/sigman/threshold`, MIT): a one-node decision tree with class weights {1, 20}, reported with accuracy, F1, MCC and recall. GymLab's version is rewritten on scikit-learn, with attribution in `calibrate/threshold_screen.py`. The Ullmann project (`external/sigman/ullmann_project`) combines thresholds on three components in a depth-3 tree, which is why up to two gates on different components multiply. That repository has **no licence**, so it is read only and nothing is ported from it.
- **CopperMap** (`external/sigman/CopperMap`, MIT). A classifier for Cu-catalysed C–N couplings: success means yield above 20% (README), with nearest-neighbour ligand suggestions and a confidence map, all at one fixed set of conditions. It loads pickled models (`CopperMap.py`, `load_pickle`), so GymLab never runs it (CLAUDE.md). It contributes no code. It supports two choices already made: a binary success cut as the first question to ask of sparse screening data, and the warning that a model trained at fixed conditions does not transfer to others (README, "Domain of Applicability").
- **ROBERT** (`external/robert`, MIT, commit 2426405). An automated low-data ML workflow: curation, a model zoo with Bayesian hyperparameter search, permutation feature importance, and a PDF report with a "CheckML" score. Three of its checks address weaknesses GymLab's validation does not yet cover. They are proposed for validation **version 2** (Section 7), not added to version 1, whose protocol is frozen:
  1. *Falsification controls* (`robert/verify.py`: y-mean, y-shuffle, one-hot). A model must beat the mean, must fail when the yields are shuffled, and must beat a model that sees only component identities. The one-hot control is the important one for GymLab: it asks whether the descriptors carry information beyond "which ligand". In GymLab terms that is a sensitivity variant with every descriptor slope removed, leaving the per-level and per-pair effects (like the `unsigned` variant of D-047). Cost: one more set of fits per subsample (a long run).
  2. *Extrapolation to the top* (`robert/utils.py`, `sorted_kfold_cv`). The rows are sorted by y and cut into contiguous folds, and ROBERT reports the worse of the top and bottom folds. For optimisation only the **top** fold matters: can the model rank designs better than any it was fitted on? The bottom fold is mostly zero yields here and would say little. Proposal: a top-fold diagnostic on the calibration rows of each subsample, reported without a pass level.
  3. *Applicability domain by leverage* (`robert/utils.py`, `applicability_domain_plot`: h = xᵀ(XᵀX)⁻¹x, computed from the training rows only). This is useful for the new kraken ligand sets (Section 4.4): a generated world whose ligands lie far outside the calibration ligands' descriptor domain extrapolates the posterior. Proposal for the Phase 3 audit: report each new ligand's leverage against the calibration ligands, and flag any above the calibration set's own maximum. That threshold needs no outside constant.
- **Not adopted.**
  - *ROBERT's models as GymLab's model.* GymLab's calibrated model is mechanistic by design (Section 6). ROBERT could still serve as a well-known low-data ML comparator in M8, run in its own environment (Python 3.10 and its own requirements, as with Summit) on the same calibration subsamples. That is a long run, for the PI to schedule.
  - *The CheckML score as a pass criterion.* It is a heuristic rubric. GymLab's pass levels are fixed in the plan (Section 7), and a second scoring scheme would invite tuning towards it.
  - *Hyperparameter search on cross-validation scores.* GymLab's priors are set before data (Section 6.2). Selecting them on cross-validation would be a form of the tuning the plan forbids.
- **The review.** Haas, Kalyani and Sigman, *Sci. Adv.* 11, eadt3013 (2025) is cited in D-047 and D-048 from the copy the PI attached in conversation. It should be placed in `external/papers/` and given a checksum in `sources.md`.

- **Addition (same day): a prior-only control.** The cheap form of ROBERT's y-shuffle test is to score the model's predictions from its priors alone, with no data. If that already scores well, the priors, not the 50 points, carry the result. That bears directly on the four Shields signs (D-047). It needs no fit, and it would be logged as a validation run like any other scoring. M8 already includes a GP on one-hot identities; the one-hot control above is the same test for the mechanistic model.

*PI request; Claude Code (assessment); PI to decide on the version 2 proposals and the ROBERT baseline run.*

**D-050 (26 Nov 2026). Validation is for the core; perturbed worlds get their own four checks.** The PI asked whether M1–M8 are too strict for worlds with added cliffs, extra maxima or roughness, which by design differ from the real grid, and how to balance realism against novelty. Assessment: the plan's structure already separates the two (a validated core, and worlds built from it with dials and layers), but it never says that M1–M8 apply to the core only, and it has no explicit realism-versus-novelty axis. Recorded here:
- **The core stays strict and unchanged.** M1–M8 test one claim: the mechanism, fitted on 50 points, predicts the real chemistry. That claim is what anchors every world in chemistry, so it is not loosened. Evidence about real chemistry comes only from the core, M9 and the one-off held-out test (P1.9).
- **Perturbed worlds are not scored against the real grid.** Each passes four checks of its own, mostly already in the plan:
  1. *Physical validity*: yields within 0–100%, mass and catalyst conserved, rate constants and activation energies inside the Appendix A ranges. Largely true by construction, because every dial and layer acts on rate constants (Section 9.3, rule 2).
  2. *A plausibility envelope*: landscape statistics (Appendix D, plus the zero-yield share and the cliff share of D-047) inside the range seen across several real data sets (Shields, Perera, Ahneman, Reizman), not matched to one. **Rule:** landscape statistics of a real data set may be computed only after that set's own validation (CLAUDE.md), so the envelope grows as P1.11 and P1.12 pass. Until then it is Shields only (M10).
  3. *Novelty*: a measured distance from the core (Spearman ρ of true yields, top-5% overlap, whether the optimum moves) that lands in a band set by the dial.
  4. *Solvability and discrimination*: Section 9.5 already requires it. GP-EI must beat random search and the correct-structure agent must beat GP-EI, so the task is neither trivial nor impossible. Section 9.4's confirmation test does the same for each invented layer.
- **One axis.** Dial strength sets the distance from the core. Episodes can be sampled across that range, and agent results reported per band. Results on perturbed worlds measure how agents generalise, not how they would do on real chemistry.
- **First measurement: the sparsity dial (D-048)**, ten prior worlds, true yields against the dial-0 world:

  | Dial | Spearman ρ, median (min) | Top-5% overlap, median (min) | Optimum unchanged |
  | --- | --- | --- | --- |
  | 0.5 | 0.96 (0.84) | 0.83 (0.34) | 5 of 10 |
  | 1 | 0.87 (0.66) | 0.58 (0.06) | 3 of 10 |

  The dial adds novelty as well as difficulty: the fastest catalyst system is often not the best-yielding one, so stretching catalyst differences moves the optimum in most worlds.
- **Where it is built.** Novelty metrics and the envelope check go into the Phase 3 dial report (P3.5) and the audit (Section 9.4).

*PI proposal; Claude Code (assessment); PI to confirm.*

**D-051 (26 Nov 2026). Universal prior predictive criteria; a universal default for the catalyst-lifecycle slopes.** The PI judged two Phase 1 choices too specific to Shields.
- **Prior predictive criteria (a deviation from Section 6.4, at the PI's request).**
  - *Assessment.* The numbers come from the plan, not from the Shields data. But they fix where the yield distribution must lie: 5–60% zero-like and at most 5% of designs above 99%, pooled over draws. A chemistry whose real screen is mostly dead would fail with correct priors. A prior predictive check should rule out absurd data, not reproduce one data set.
  - *New rules* (`calibrate/prior_predictive.py`). Each prior draw is a possible world. The check now asks three things of the set of worlds:
    1. few dead worlds: at most 10% of draws with ≥ 95% of designs inactive (true yield < 10%, the y-cut of D-047);
    2. few saturated worlds: at most 10% of draws with ≥ 50% of designs above 99%;
    3. openness about sparsity: across draws, the inactive share's 10th percentile is ≤ 25% and its 90th is ≥ 50%. Real screens range from well distributed to heavily skewed (Haas, Kalyani and Sigman, *Sci. Adv.* 2025, p. 2, Fig. 1B), and a prior must allow both before it sees data.
  - The limits are conventions about what makes a screening task degenerate, set before any data. A chemistry may override them under `prior_predictive` in its priors file, with a reason. Section 6.4's statistics are still reported, for information.
  - D-034's centring of the side slopes stays, for its mechanistic reason (both pathways share the intermediate), not because of the old 5% limit.
  - Shields version 2 (D-052) passes: dead worlds 1.8%, saturated 0%, inactive share 0.7% (10th percentile) to 76.3% (90th). On the old statistics: 7.5% zero-like and 4.15% above 99%, pooled.
- **Lifecycle slopes.**
  - *Assessment.* The mechanism was already general: each chemistry lists the descriptors its deactivation slopes may use. What was specific was the stated reason, "Pd decomposition is controlled by the ligand". The general reason is identifiability. With endpoint yields at one reaction time, a lifecycle rate enters the yield only through the catalyst's effective lifetime Λ. Slopes on every descriptor therefore formed ridges with the turnover slopes and stopped NUTS mixing (D-036).
  - *New default* (`calibrate/priors.py`, `process_descriptors`).
    - Activation and deactivation slopes use the descriptors of the components the configuration marks `catalyst: true`: metal precursor, ligand, catalyst or photocatalyst.
    - An explicit list in the priors file wins.
    - With nothing marked, every descriptor is used.
    - A component known to kill the catalyst (a coordinating solvent, a base that degrades it, a poisoning substrate) is added explicitly, with a reason.
    - Data with reaction time as a factor (Reizman) identify k_dec better and could carry more descriptors.
  - *Effect on existing chemistries.* Shields marks its ligand, so the slopes are the same set as in version 1 and the model is unchanged by this part. The toy marks its catalyst, and its explicit list stays.

*PI request; Claude Code (assessment and design); PI to review.*

**D-052 (26 Nov 2026). Shields model version 2: sign-free slopes and gates from the activity-cliff screen.** The PI decided to adopt option (b) of D-047's revised proposal: decide on principle, before any version 2 score, and validate version 2 once. Version 1 stays reported as validated.
- **Configuration** (`configs/chemistry/shields_direct_arylation.yaml`, now `version: 2`).
  - Every slope is sign-free (`signs: {}`).
  - The threshold operator is `{mode: infer, on: auto, sign: open}`.
  - Version 1's descriptor-note knowledge is kept, unused, as `literature_signs` (the four signs) and `literature_gate` (the gate on `ligand.vbur_min`). `ChemistryConfig.with_literature()` imposes it again.
  - The priors file is unchanged apart from D-051.
- **Sensitivity variants (P1.8).**
  - `unsigned` is replaced by `literature`, which imposes version 1's signs and gate before the fit. It is version 1's model on version 2's subsamples, so it measures what the knowledge adds.
  - `gate_off` now also removes screened gates.
- **Three faults found and fixed while preparing version 2**, each of which would have corrupted it silently:
  1. Selection records did not store screened gates, so the reference fit and the sensitivity variants would have dropped a kept gate.
  2. SBC results resumed from one file per chemistry, so a version 2 SBC would have reused version 1's 100 simulations. Results and reports are now kept per model version (`phase1_sbc_v2.md`).
  3. The protocol and the sensitivity runner accepted any `--version`, so version 2's model could have been scored as version 1. A requested version must now match the configuration's model version; earlier versions are rerun from their frozen commit.
- **Selection fixes (from D-044).**
  - A fold fit that fails its check is refitted once at double length before it counts as failed.
  - Candidate folds are skipped when the base model's folds fail, because no candidate can be kept against them. In version 1 that wasted about 40 fits in each of 27 subsamples.
  - Comparisons between different estimators (k-fold against LOO) are no longer reported as numbers.
- **What must run before version 2's verdict.** All of these are long and need a free laptop:
  1. the prior predictive check (done, passes; D-051);
  2. SBC of version 2's base model, 100 simulations (`uv run python -m gymlab.calibrate.sbc run --n 100 --workers 5`);
  3. validation version 2 (`uv run python -m gymlab.validate.protocol run --version 2 --workers 6`), logged in `docs/validation_log.md` before any score is read;
  4. P1.8 with the `literature` variant.
- **Cost, and is the pipeline too complex? (PI question)**
  - The model is not: one fit takes minutes.
  - The cost is the plan's structure-selection protocol. Selection runs inside every subsample (R1). PSIS-LOO is unreliable at 50 points, so 177 of version 1's 192 comparisons fell back to 10-fold cross-validation, at 1 + C full fits and 10(1 + C) fold fits per subsample. The median was 72 minutes per subsample, six at a time. Version 2 adds up to two screened-gate candidates (up to 77 fits), offset by the skipped folds. Estimate: about 30 hours.
  - The 48 ligand × base effects are why LOO fails: each calibration point is nearly the only information about its own pair, so leaving it out changes the posterior a lot. They are a legitimate hierarchical term, though, because that one point does inform its pair's prediction for the other 35 rows. K-fold is the right estimator here, and removing the effects to suit LOO was rejected.
  - Options for the PI: (a) patience, recommended for version 2; (b) a power study of the selection at 50 points (needs fits), then drop from per-subsample selection any candidate that cannot be detected at 50 points, keeping it for the reference fit; (c) 5-fold instead of 10-fold, which halves the fold cost but departs from the plan's 10.

*PI decision (version 2); Claude Code (implementation); PI to review.*

**D-054 (26 Nov 2026). The long-run queue after version 2.** With Shields model version 2 defined (D-052), every Shields run must use version 2's code and configuration. The runners now refuse a version that does not match the configuration: protocol, sensitivity and reference fit, M9 and the extended test. Assessment of the queue:
- **Run.**
  1. *SBC of version 2's base model*, 100 simulations: required by the plan before validation, because version 2's base model (no gate, sign-free slopes) is new. Version 1's SBC took a mean of 189 s per simulation, about 1.1 h on 5 workers. It writes `reports/phase1_sbc_v2.md`.
  2. *Validation version 2 at n_cal = 50* (`--only n50`), the 60 subsamples the pass levels use, once the SBC passes. Version 1 took a median of 72 minutes per subsample, and version 2 adds up to two gate candidates: about 14 h on 6 workers. It resumes if stopped. Its start is logged in `docs/validation_log.md` with the commit before any score is read.
  3. *Validation version 2 at n_cal = 25 and 100*, the learning curve, afterwards: about 10–12 h.
- **Drop.** Finishing version 1's learning curve (34 subsamples, about 8–10 h). Version 1's verdict at n_cal = 50 stands. A learning curve should describe the model that will be used, and version 2's run includes one.
- **Replace.** P1.8 on version 1 (160 fits, including `unsigned`). P1.8 belongs to the adopted model, and `unsigned` means nothing under version 2. It runs on version 2 after its validation, with `literature` in place of `unsigned`.
- **Postpone.** M9 and the development viewer, which need P1.8's reference fit. The extended test (P1.9) runs once, on the final model only.
- **Unchanged and still blocked.** The toy SBC (about 18 h per fit) waits for the PI's choice; option (b), fixing the binding constants, needs a code change first.
- **Optional and small.** P1.12 on Reizman case i (unaffected by D-051, because its ligands have no descriptors). The formulation validation (P2.3) has never been timed: smoke-test one subsample before a full run, and never in parallel with Shields.
- **Missing.** A selection-level gate-recovery study: does the elpd rule keep a planted gate at 50 points? That is the second half of D-053, and about 2–3 h for 20 worlds, but it has no runner yet.

*Claude Code (assessment); PI to approve the queue.*

**D-053 (26 Nov 2026). The gate-discovery study; the screen's split is now chosen by MCC.** The PI asked for a test of the gate-discovery mechanism (D-047).
- **Study** (`audit/gate_recovery.py`, report `reports/phase1_gate_recovery_shields_direct_arylation.md`). It uses prior worlds of Shields version 2 with the real ligand descriptors, and reads no real outcome.
  - In each world, a gate is planted on a screenable descriptor: random direction, a threshold between the second-lowest and second-highest level values, and a width from the prior.
  - 50 random designs are measured with the world's noise, detection limit and failed runs, and the screen runs as selection runs it. The same world without the gate gives the false-alarm rate.
  - Power is reported by visibility (the share of the pool whose noise-free active status the gate changes) and by width. The study lives in `audit/` because visibility needs noise-free yields.
- **The split.** On the first development worlds (seed 7), the tool's weighted split (class weights 1 : 20) missed a plain cliff. One run at 11%, just above the y-cut, probably through noise, pulled the threshold past a dozen inactive runs, and the split's MCC fell to 0.54, below the permutation test. The split is now the threshold with the largest MCC, in either direction, with recall breaking ties. The test statistic is MCC, so this is the coherent choice, and the tie-break keeps the tool's preference for not discarding active runs. `one_node_split` keeps the tool's exact rule for reference.
- **Evaluation** on 200 worlds with a different seed (20261126):
  - power 30% over all planted gates, and 60% for the 50 clear cliffs (width < 0.25 z, changing at least 20% of designs);
  - by visibility: 3% (0–5% visible), 12% (5–20%), 54% (20–50%), 56% (50–100%);
  - by width: 46% (< 0.2 z), 29% (0.2–0.4), 13% (≥ 0.4). A wide gate is a slope, not a cliff;
  - false nominations 8.5%, above the nominal 5%, because per-ligand random effects can mimic a cliff. The elpd rule is the second filter;
  - median distance of the cut from θ, when found: 0.32 z. In an active world the visible cliff sits where the gate has cut turnover several-fold, not at θ. θ's prior (sd 0.5 z around the cut) lets the fit move it.
- **Old split against new**, paired on the same 200 evaluation worlds. The weighted split found 21.5% of planted gates and 22 of the 50 clear cliffs (44%), with 5.0% false nominations. The MCC split found 29.5% and 30 of 50 (60%), with 8.5%. Pair by pair, the MCC split found 24 gates the weighted split missed and missed 8 it found (McNemar p = 0.007). It raised 10 false nominations the weighted split did not, and avoided 3 (p = 0.09). So power rises clearly, and false nominations rise too, though not significantly at this size. That trade is accepted because the elpd rule filters false gates. The MCC split is also coherent with the test statistic, fixes the failure seen in development, and runs about a hundred times faster, which makes the screen cheap inside every fold.
- **Not tested.** Whether the elpd rule keeps true gates and rejects false ones at 50 points needs fits (D-054).

*PI request; Claude Code (study and change); PI to review.*

**D-055 (26 Nov 2026). Universality audit: what is still hard-coded from Shields or the HER data set.** The PI asked for the whole pipeline to be checked for facts taken from the two anchor data sets instead of logic that transfers to a similar catalysis problem. Full findings, with file and line references: `docs/universality_audit.md`.
- **Fragile conventions and dormant faults, all neutral for Shields version 2:**
  - A1: temperature, concentration, loading and time are recognised by factor name, so a factor called `temp_C` would silently lose its Arrhenius term.
  - A2: upper censoring is hard-coded at 99.5, and the configuration's `censor_high` is ignored.
  - A3: the detection limit lives in two places.
  - A4: T2 substrate amounts have silent defaults that differ between model and world (base ratio 2.0 against 1.5).
  - A5: the concentration defaults are inconsistent when a chemistry has no concentration factor; harmless only because of `order: none`.
  - A6: the reaction time sits in the priors file, not with the fixed conditions.
- **Assumptions of the percent-yield scale** (the 10% cut, 99% saturation, the 30-point cliff). They hold for yield data and need relative definitions for other observables.
- **Template assumptions declared per chemistry** (T1's processes, the reduced form, the shared intermediate), and **steps scoped to Shields by the plan** (M9, M10, P1.8–P1.10, one sensitivity variant).
- **The HER formulation model is bespoke.** Components, bounds, baseline, acid-base systems and light absorption are written into `calibrate/formulation_model.py`. Only `kinetics/latent.py` is general. Compiling the T6 world from the configuration is Phase 2 work.
- **Coverage gaps, not logic:** the catalogue has no substrate, nitrogen-ligand, carbene, metal or additive classes, and the subsample sizes are absolute.
- **No code was changed.** The runners start a fresh process per task and re-import the code from disk, so editing `gymlab/` during tonight's SBC and validation would change the code later tasks run. The fixes are queued for after the runs, in the order given in the audit. A1–A5 are small, testable and neutral for Shields.

*PI request; Claude Code (audit); PI to approve the queue.*

**D-056 (27 Nov 2026). The universality fixes of D-055.** At the PI's request ("fix all"), everything D-055 found is fixed except the descriptor catalogue's missing classes, which need sourced values. The work was done in a separate git worktree so that the main folder stayed frozen in case tonight's runs had started. Each fix is tested, and Shields' model is unchanged: the regenerated prior predictive report has the same numbers to the last digit.
- **Quantities, not names (A1).** Amounts and conditions declare `quantity: temperature | concentration | time | loading`. Older configurations still work through the known names. For the kinetic templates (T1, T2), every amount or condition must be recognised, so a factor called `temp_c` without a quantity is an error, not a silent loss of the Arrhenius term. Two factors cannot be the same quantity. The encoder, the model, the prior sampler and the geometric spacing of range factors all use `factor_for`. Time units come from the factor's unit.
- **Censoring from the configuration (A2, A3).** `measurement.range` gives the reported scale: a value at its lower end is below the detection limit, and a value at its upper end is saturated, right-censored at `measurement.censor_high`. There is one detection limit, `measurement.censor_low`, and a priors file's `noise.lod` must agree with it. The likelihood, its NumPy twin for integrated LOO, the SBC simulator and the worlds' measurement all read these values, and the likelihood refuses to run without them.
- **T2 amounts (A4).** One function, `t2_amounts`, serves model and worlds. It reads the fixed conditions the priors file names, and the T2 code raises an error instead of falling back on 0.2 M, 1.5 or 2.0 equivalents.
- **Concentration and order (A5).** Without a concentration factor, the encoder and the model both use a reference of 1, so c/c_ref = 1. That was 0.1/1.0 before: a factor of 10 in the product-inhibition and off-cycle terms of the toy and Reizman. The priors' order term must agree with the presence of a concentration factor.
- **Reaction time (A6).** It is read from the fixed condition with `quantity: time` (Shields: `time_h`, 24 h, Shields SI p. 61). A priors file's `t_rxn_h` must agree with it.
- **Cuts relative to the observable (B).** The cliff screen's active cut, the sparsity dial's inactive cut, the prior predictive's inactive and saturation cuts, and M10's cliff jump are now 10%, 10%, 10% and 99%, and 30% of `measurement.range`. For percent yields these are the old numbers.
- **Lists from the configuration (D).** The protocol's design, component and condition lists, M10's factor lists, and the `alt_descriptors` sensitivity variant (`alternative_descriptors` in the configuration) come from the configuration.
- **Subsample sizes (G).** A calibration size is used only if it is at most half the data, so a 90-point set keeps n_cal = 25 only. Shields keeps all three sizes.
- **The formulation world (E).** The rate law takes the components' roles from a `t6` block in the priors file: the strong cations, the acid–base systems with their stoichiometry, the donor and which of its forms are active, and the absorber. The model takes its amounts, bounds, baseline recipe and parameter names from the configuration and that block. A regression test reproduces the old hard-coded rate law to 10⁻¹², and shows that a chemistry with every component renamed gives the same numbers. The HER prior predictive report was regenerated.
- **Not fixed:** the descriptor catalogue still has no substrate, nitrogen-ligand, carbene, metal or additive classes. Adding them needs sourced values; the MLIP route can compute sterics meanwhile.

*PI request; Claude Code (implementation); PI to review.*

**D-057 (27 Nov 2026). Tonight's tests, redesigned after D-056.** The PI asked for the long runs to be redesigned given all the changes. D-056 leaves Shields' model unchanged, so SBC and validation of version 2 stand. Three things change:
- **A new study before the validation: selection recovery** (`audit/selection_recovery.py`). This is the half of the gate-discovery test that D-053 could not do without fits: does the full selection keep a planted clear cliff at 50 points, and does it keep no gate in the same world without one? It uses 12 + 12 prior worlds, with the other structure candidates switched off to isolate the question, in about 1.5–2 h on 6 workers. It does not gate the validation, but it says how to read version 2's gates. If the rule rarely keeps a clear cliff at 50 points, version 2's validation will mostly score the base model.
- **One command, with the checks built in** (`uv run python -m gymlab.validate.queue_v2`). It runs the SBC, then stops unless at least 85 of 100 fits are accepted and no parameter's ranks fail among them (version 1's second SBC: 93, none). Then it runs selection recovery, logs the validation start in `docs/validation_log.md` with the commit before any score exists, and runs validation version 2 at n_cal = 50. `--learning-curve` adds n_cal 25 and 100. Every step resumes.
- **Version 2's validation report has its own file**, `reports/phase1_validation_v2.md`. Before this fix it would have overwritten version 1's report.
- **Expected time:** SBC about 1–1.5 h, recovery about 1.5–2 h, validation at n_cal = 50 about 14 h; about 17 h in all. Started at midnight, it should finish in the late afternoon. It resumes if stopped in the morning.

- **Design review before the run (PI request).** Six findings:
  1. *The SBC gate's false alarm.* Flagging any parameter at χ² p < 0.01 over about 30 parameters would stop a well-calibrated model about one night in four (1 − 0.99³⁰ ≈ 26%). The gate is now family-wise: p < 0.01 divided by the number of parameters (Bonferroni). The report still lists the per-parameter 1% flags.
  2. *The SBC gate crashed with no accepted fits.* It now refuses cleanly.
  3. *Selection recovery could stop the whole queue.* A world with no clear cliff on offer would have raised an error and aborted the queue before validation. Such a world is now recorded as skipped.
  4. *Selection recovery's precision.* With 12 worlds per arm, a share of 6 of 12 has a 95% Wilson interval of about 25–75%, enough to tell "rarely" from "usually", not more. The report prints the intervals, and the clear-cliff choice makes its power an upper bound.
  5. *Order kept.* Recovery runs before the 14 h validation because it is the first time the gate path meets real fits: a fault there would also break the validation.
  6. *Sleep.* On battery the laptop sleeps after 3 minutes (mains: never). The queue asks Windows to stay awake while it runs.
- **What the run does not test.** SBC covers version 2's base model only, not fits with a screened gate; recovery only partly covers those. The validation estimate (about 14 h) may run to about 18 h if many subsamples nominate gates.

*PI request; Claude Code (design and review); PI to run.*

**D-058 (27 Nov 2026). Every other run needed to check the current code and architecture.** The PI asked for all logical and necessary tests to be run. Assessment, with tonight's `queue_v2` already running:
- **Version 2's SBC result** (in `queue_v2`): 89 of 100 fits accepted (version 1: 93), and no parameter fails the family-wise gate. Two parameters are prior-driven, `order_side` and `E_side` (version 1 had four). One parameter, `sigma_rel`, is flagged at 1% per parameter (χ² p = 0.008), with histogram 12 9 2 17 12 7 4 8 12 17. The pattern has no shape: no slope, U or hump. One flag in 29 at that level occurs about one time in four by chance, and version 1's `sigma_rel` was uniform (p = 0.20). It is reported as one to watch, not acted on. Under the per-parameter gate first written, this flag would have stopped the queue (D-057).
- **Capacity.** With six recovery workers the CPU averaged 31% and 31 GB of memory was free, so the checks that do not depend on tonight's validation run now, one process at a time, beside the queue (`queue_after a`):
  1. the Reizman case i prior predictive check (P1.12's prerequisite, never run);
  2. if it passes, P1.12 itself: lifecycle modules by structure selection, the whole case as calibration tier, no validation score;
  3. the toy prior predictive under the D-051 criteria;
  4. a formulation fit smoke: one calibration subsample, with and without pairwise terms, diagnostics and times only, no validation score. It is the first real fit of the configuration-driven T6 model (D-056).
- **After the queue** (`queue_after b`, which waits for it): if version 2 passes M1–M8, P1.8 (the reference fit and the eight sensitivity variants, logged first), then M9 and M10; then version 2's learning curve. If version 2 fails, P1.8, M9 and M10 are skipped, because they belong to a validated model.
- **Not run, on purpose:**
  - the toy SBC (about 18 h per fit; the option is the PI's);
  - P1.11 (the data set is the PI's choice);
  - P1.9 (once, on the final model, after the PI's verdict);
  - the formulation validation: D-041 to D-043 await the PI's review, which the guide recommends before any formulation score is read.
- **Safety.** The running queue re-imports the Shields modules for every task, so these runners touch none of them. Only a new module and a scoring-free `smoke` command in the formulation protocol, which the queue never imports, were added.

*PI request; Claude Code (assessment); runs started 27 Nov.*

**D-059 (27 Nov 2026). The queue stopped on a logging bug; every long-run pool now keeps finished work.** `queue_v2` stopped at 00:56 during selection recovery, after the SBC and its gate had passed. It started no validation, so no validation score exists and none was read.
- **Cause.** World 1 had no clear cliff on offer, so its record was written as skipped (D-057, finding 3). The progress line printed after it then read `kept_gates`, which a skipped record does not have. The resulting `KeyError` ended the run. D-057's fix to skipped worlds was therefore incomplete: it handled the record but not the line printed after it, and the test did not cover that line.
- **Second fault, found while tracing the first.** All five long-run pools (SBC, selection recovery, validation, sensitivity, M9) used `ProcessPoolExecutor.map`, which returns results in submission order. A slow first task (world 0's gated arm took 44 min) holds back results that have already finished, and one exception, from a worker or from the loop that writes results, ends the run. After the crash the pool ran on for about 50 min with nothing writing its results: the process exited at 01:47, and that work was lost.
- **Fix.** A new module, `gymlab/parallel.py`, provides `run_tasks`. It returns each result as it finishes and hands back a failed task's traceback instead of raising it. The caller records the error and goes on, and a rerun retries the task, since every runner skips finished work. If the caller stops early, tasks not yet started are cancelled. Validation and sensitivity also write `<key>.error.txt` next to the results, and the validation report lists those subsamples in bold as having raised an error, so a failure is not hidden as "not run". The selection-recovery progress line handles skipped worlds. Tests: `tests/test_parallel.py` and a progress-line test in `tests/test_selection_recovery.py`.
- **Restart.** Both queues were restarted from the fixed commit. Finished work is kept: all 100 SBC simulations (the gate is re-evaluated identically), and selection recovery's world 0, both arms, and world 1's gated arm, which was skipped. Last night's logs are kept as `queue_v2_run1.*` and `queue_after_b_run1.*`. `queue_after b` stopped correctly, as designed, when `queue_v2` died without "done", and it was restarted to wait for the new process.
- **Part a finished** (`queue_after a`, D-058); results for the PI:
  1. *Reizman prior predictive:* pass (dead worlds 5.2%, saturated 0%, inactive share 9.9% to 80.4%).
  2. *P1.12:* on Reizman case i, neither lifecycle module meets the rule. Activation has Δelpd +1.5 (SE 2.1) and second-order deactivation −0.5 (SE 0.8), so the base structure is selected and the fit is accepted (`reports/phase1_lifecycle_reizman_suzuki_i.md`).
  3. *Toy prior predictive:* **fails** the D-051 rules. 18.4% of draws are dead worlds (limit 10%), and the inactive share's 10th percentile is 49.2% (limit 25%). It is not a regression: the priors' SHA and the old statistics are unchanged (zero-like share 42.5% before, 42.4% now). The toy's priors are sparser than the universal rules allow. A prior revision is the PI's call; nothing that is scheduled uses the toy.
  4. *Formulation smoke:* the base T6 fit from the configuration (D-056) is accepted (r̂ 1.00, no divergences, 32 min). The pairwise fit is **not** accepted: r̂ 1.03, 37 divergences, tail ESS 75, 2.2 h, on the first n_cal = 50 subsample. Before the formulation validation, the pairwise terms need a sampling fix (non-centred form or tighter scales), or the selection must treat a failed pairwise fit as "not kept". No validation score was read.

- **Selection recovery's summary, corrected while it ran.** Selection runs the screen only after the base fit passes its checks (`calibrate/select.py`). A gated world whose base fit failed therefore showed "nothing nominated", and the report would have counted it as a miss by the screen. The screen's share is now over the worlds it actually screened. "Kept" stays over all gated worlds, as the validation would see it, and a new row gives the share kept when nominated. Only `summary` and `report` changed; the running workers use `run_world`, which is untouched. Interim results on 17 records (not a reading of any validation score): the screen nominated the planted gate in 3 of 6 screened worlds, in line with D-053's 60% for clear cliffs. The rule kept 1 of those 3 (Δelpd 4.1, SE 2.05; the others reached 3.7 and 2.8). No null world kept a gate. 4 worlds were skipped (no clear cliff on offer).

*Claude Code (diagnosis and fix); PI asked for the restart and monitoring.*
**D-060 (27 Nov 2026). More of the laptop for the long runs; the GPU is not used.** The PI saw the CPU at 14% and asked for the machine to be pushed, the GPU included.
- **Why the CPU was low.** The queue ran 6 workers, and each NUTS fit draws its 4 chains one after another on one device, so a worker keeps about one core busy. The laptop has 12 cores and 24 threads (Ryzen AI 9 HX 370) and 63 GB of memory. A worker uses about 1.5–1.9 GB. At the time only selection recovery's last two fits were running.
- **Workers: 14 for validation and for part b** (sensitivity, M9, learning curve), within memory with about 10 GB to spare. More workers do not change any result: each fit is seeded by its subsample, not by its worker.
- **One pool for the whole validation.** With `--learning-curve`, the queue now runs all 100 subsamples in one pool, n_cal = 50 first, so the pool does not drain between sizes. The M1–M8 verdict still uses n_cal = 50 only.
- **Seeds by place in the plan.** With `--only n25`, a subsample's seed used to be its place in the filtered list, so n25 subsample k shared n50 subsample k's seed. The seed is now its place in the whole plan (`validate.protocol.tasks`). n_cal = 50 comes first, so its seeds are unchanged. No version 2 learning-curve fit had run, so nothing is affected. Test: `test_seeds_follow_the_whole_plan_whatever_the_filter`.
- **The switch.** The queue's main process and part b were stopped before validation started, and the two selection-recovery fits still running were left to finish (stopping a parent does not stop its children on Windows). `selection_recovery report --after-pid` writes their report when they end. The new queue (`--skip-recovery --learning-curve --workers 14`) logs to `queue_v2b.log`, and part b, given `--queue-log`, waits for it.
- **The GPU (RTX 5090 Laptop) is not used, for two reasons.** JAX has no CUDA build for native Windows, so the GPU would need a separate WSL2 environment with new dependencies, and dependencies are not changed inside a phase. The fits are also a poor fit for a GPU: CLAUDE.md requires float64, which consumer GPUs run at about 1/64 of their float32 speed. Each fit is a sequential NUTS chain on 50 points, where kernel-launch overhead would dominate. Parallelism across fits, on the CPU, is the effective lever.

*PI request; Claude Code (assessment and change).*
**D-061 (27 Nov 2026). Selection recovery's result, and why version 2's fits mix poorly. For the PI's review.**
- **Selection recovery** (`reports/phase1_selection_recovery_shields_direct_arylation.md`): 10 prior worlds with a planted clear cliff and the same 10 without one, at 50 random designs each. 4 further worlds had no clear cliff to plant.
  - The screen nominated the planted gate in 6 of the 9 worlds whose base fit passed (D-053 measured 60% on clear cliffs).
  - The elpd rule kept it in 2 of those 6 (Δelpd 4.1 and one other). The rest stayed below the rule: median Δelpd 3.2, against a threshold of 4 and 2 SE.
  - Over all 10 gated worlds the rule kept the planted gate in 20% (95% Wilson interval 6–51%). It kept a gate in no null world (0 of 10; interval 0–28%), including one where the screen proposed a false gate.
  - Reading: at 50 points the rule is conservative. It rarely adds a false gate but usually misses a true one. The cost is the Δelpd threshold, not the screen. Version 2's validation will therefore mostly score the base model.
- **Version 2's rejected fits.** Early in the validation run, most finished fits failed their diagnostics on mixing (R̂ 1.02–1.05, bulk ESS 88–299). Rejected fits finish first because selection stops at once, so the early share is biased upwards; the final count comes with the report. To find the cause, one rejected subsample's base fit (`n50_random_04`) was refitted exactly as `select` runs it (same seed, calibration rows only, through its DataGuard; no validation row read, no metric computed).
  - The worst-mixing parameters are not slopes or gates, and no chain sits in a mirror-image mode, so sign-free slopes are not the cause.
  - The worst-mixing parameter is the noise term `sigma_abs`, with chain means 10.3, 10.2, 11.4 and 7.3 against a within-chain sd of about 6. Next come `sigma_rel` and `tau_ligand`, followed by the ligand random effects. One chain moves slowly along a ridge where absolute noise, relative noise and the ligand random-effect scale trade off.
  - This matches the one SBC flag: `sigma_rel`, at 1% per parameter (D-058).
  - Likely mechanism: version 1's literature gate on `vbur_min` explained the inactive-ligand dead zone. Version 2's base model, with no gate kept, leaves it to slopes, ligand effects and inflated noise. Every subsample so far has selected the base structure.
- **Space-filling subsamples, added at 09:50 and corrected at 11:55.** At 09:50 version 2 had accepted none of the first 8 space-filling fits finished, and this entry read that as a design-type effect.
  - **Correction:** that was an artefact of finishing order. Rejected fits finish in about a minute and accepted fits in 20–110 minutes, the same bias noted above for the early overall count.
  - Final at n_cal = 50: version 2 accepted **19 of 30 random and 19 of 30 space-filling** (38 of 60), against 23 and 25 in version 1 (48 of 60). Version 2 rejects more, but equally in both design types.
  - The calibration-only refit of `n50_spacefill_01` still stands, as a fact about that subsample. It reproduced the record exactly. Mixing was nearly fine (R̂ 1.007, bulk ESS 971, no divergences); tail ESS was 360, against 400, even after the doubled-draw retry. The noise model again sat at an extreme: relative noise near 0.54 and `sigma_abs` against zero.
  - What is withdrawn is only the claim that space-filling designs are affected more.
- **A detail of the acceptance rule.** `diagnose` takes R̂ from `arviz.summary`, which rounds to two decimals. "R̂ ≤ 1.01" has therefore meant R̂ < 1.015 in every version and in SBC alike. Comparisons between versions are not affected; the rule should say so, or use unrounded values from version 3.
- **Outcome (13:00).** Version 2 passes M1–M8 on its 38 accepted n_cal = 50 fits (`reports/phase1_validation_v2.md`). Results are close to version 1's (ρ 0.69 against 0.73, top-5% recall 0.42 against 0.41), with no literature signs or gate. The base structure was selected in all 100 subsamples, and `sigma_rel` is prior-driven in 98% of fits, which fits the noise diagnosis above. The pass stands as run; the options below concern a version 3 and are for the PI to weigh.
- **Not acted on during the run.** Changing the noise model or the sampler mid-run would mix two configurations in one validation version. Rejected fits are excluded and named in the report, as in version 1.
- **Options for a version 3,** none of which depends on a validation score:
  1. Reparameterise the noise as a total scale and an absolute-to-relative split, which removes the ridge.
  2. Fixed in advance: retry once with longer chains when R̂ ≤ 1.05 is the only failure, as already done for short ESS.
  3. Revisit the Δelpd threshold for gates at small n, or keep a gate prior from the literature as the reference structure. The PI rejected a score-dependent adoption rule (D-052), so this needs care.

*Claude Code (analysis); PI to review.*
**D-062 (27 Nov 2026). The Railway deployment, rehearsed: synthetic descriptors on the public site, and `railway.json` removed.** The PI asked for a clear step-by-step deployment guide: `docs/deploy_railway.md`. Docker is not installed on the laptop, so the image was rehearsed from its parts. The rehearsal took the committed files minus `.dockerignore`, installed only `requirements-web.txt` on Python 3.11 in a fresh environment, and requested every page. Two findings:
1. **The interactive pages would have failed on Railway.** The world viewer and episode creation, through the API and Play, need the phosphine descriptor table `data/processed/descriptors/phosphines_v0.csv`. That table is kraken-derived, git-ignored and never committed (D-021), so it is not in the image: 3 viewer pages and episode creation returned errors 500 there. The local tests pass only because the laptop has the table. Fix: an opt-in switch, `GYMLAB_SYNTHETIC_DESCRIPTORS=1`, set only by the `Dockerfile`. The episode runner and the viewer then build worlds on seeded synthetic descriptor tables (`synthetic_z_tables`, the toy's mechanism), and the Worlds and Play pages say so. The kinetic model and priors are the real ones. Without the switch, the real catalogue is used and a missing table still fails loudly: nothing in the research pipeline falls back silently. The viewer cache keys on the mode, so the two kinds of world never mix. Only website modules changed (`episode/runner.py`, `web/app.py`, two templates); the running validation imports neither. Test: `test_public_site_runs_without_the_kraken_table`. After the fix, the rehearsal passed: 27 of 27 pages, an episode created, played and scored, and the SQLite store and viewer cache written to the volume path. It is also safer for the benchmark: public play no longer runs on the real catalogue's descriptor geometry.
2. **Railway no longer reads `railway.json`.** Railway's documentation, read on 27 November 2026, says Config as Code is deprecated: "New services cannot opt into Config as Code", and existing files "stop being read on 2026-12-01". The file was removed. Its settings go in the service's dashboard settings instead (health check `/health`, restart on failure, branch `main`), and the guide lists them. The `Dockerfile` is still picked up automatically, and `PORT` is injected, which the start script already reads.
- **For the PI:** if kraken's terms are confirmed (D-021), the real table could instead be supplied to the server privately, never committed. The switch then comes off.

*PI request (guide); Claude Code (rehearsal, fix and guide).*
**D-063 (27 Nov 2026). P1.8's detection-limit variants failed; fixed mid-run.** In the version 2 sensitivity run (P1.8), every fit of `lod_0.5` and `lod_2` raised `ValueError: detection limit: configuration 1.0, priors 0.5`. Since D-056, the configuration's `measurement.censor_low` is the detection limit and a priors file's `noise.lod` must agree with it, but the variant still changed only the priors. D-056's test suite did not cover the sensitivity variants. D-059's pool kept the run going: each failure was written next to the results with its traceback, and the other variants were unaffected.
- **Fix:** the LOD variants now set both values. Every variant's model was then built without fitting to check the rest: all eight build, and `template_T2` needs only the B equivalents, which the configuration gives. Test: `test_lod_variants_change_the_configuration_too`. The variant code was fixed at 13:21 while the run was going. Tasks started afterwards used the fix and were accepted; the 34 that failed earlier are retried by a second `sensitivity run` once part b's first pass ends, and the sensitivity report is then rewritten. Only the LOD branch changed, so no other variant's result depends on when it ran.

*Claude Code (found while monitoring; fix).*
**D-064 (27 Nov 2026). P1.8, M9 and M10 on version 2: M9 fails. For the PI.** Part b finished at 13:42 (`reports/phase1_validation_v2.md`, now with all three sections).
- **P1.8, sensitivity:** 160 variant fits, with the detection-limit variants retried after D-063. No variant moves M1, M2, M5, M6 or M4 beyond the plan's threshold (0.05; 5 yield points for M4). The report flags M3 in five variants, by +6 to +15 points, but M3 is a share over 12–17 accepted fits, so one subsample moves it by 6–8 points. A threshold of 0.05 is finer than that resolution, so these flags are not evidence of sensitivity. Acceptance rose in most variants, from 12 of 20 to between 13 and 17. With the literature's signs and gate imposed, M1 is 0.74 against 0.72, M2 0.40 against 0.42, and acceptance 16 of 20 against 12. So the literature knowledge helps the fits converge more than it changes the predictions.
- **M9 fails** (Section 7: "same ordering, ratio of medians within 0.5–1.5"). Experiments to reach 90% of the maximum, median:
  - GP-EI: 15 in the sampled worlds, 32 on the real grid (ratio 0.46);
  - random search: 20 against 68 (ratio 0.30);
  - the ordering is the same in both.
  Two readings, not yet separated:
  1. **The worlds are too easy.** Noise-free, the global basin covers 81% of a world's designs, against 6% on the real grid (M10).
  2. **Our GP-EI replay on the real grid is weaker than EDBO's.** The published median is 18 experiments, against our 32. That would explain the GP-EI ratio but not the random-search one.
  Deviation from the plan: 12 worlds instead of 20, because worlds are built only from accepted fits (draw 0 of the accepted fits among the first 20 random subsamples).
- **M10** (no pass level yet, R18). Measured once, the worlds match the real grid closely on:
  - cliff share: 0.229 against 0.228;
  - correlation length: 1.00 against 0.98;
  - fitness–distance correlation: −0.19 against −0.19.
  Local optima are fewer (8 against 11), and the interaction share is higher (0.34 against 0.26).
- **Failure protocol (Section 7).** Step 1, report the failed metric and its margin, is done above. Steps 2–4 are for the PI to start: ablations on calibration subsamples, a change justified by calibration evidence or a chemical argument (never by these scores), then a new version. Two checks would separate the readings without touching validation scores:
  - replay GP-EI on the real grid with EDBO's own settings (features and initial design), to see whether our 32 becomes 18;
  - measure how much of a world's top region is a broad plateau in the prior predictive worlds, which use no validation data.

*Claude Code (report); PI to decide.*
**D-065 (27 Nov 2026). The website redesigned: dark theme, a one-page 3D world explorer, a simpler home page, and current results.** The PI found the site out of step with the project, hard to navigate and too bright. They asked for a dark mode keeping the purple and green, a worlds page where everything opens on one page, dials to change the world, and a display like a Gemini-made example (a full-screen three.js landscape with sliders, hover readout and a 2D slice).
- **Why the first site looked different.** Three reasons, stated plainly:
  1. The viewer followed the plan's Section 10 literally: a self-contained analysis report per world (surface, heat maps, optima, parity, fingerprint), built once as a static file. Hence one page per world.
  2. The example computes an invented formula in the browser, so its sliders are instant. GymLab's worlds come from the Python/JAX engine, and porting the engine to JavaScript would risk the viewer disagreeing with `truth()`. The first viewer therefore shipped precomputed data with no live controls.
  3. The site copied the light colours of the project figure.
  The first two were design choices; their effect on the visitor was a misjudgement of what the site was for.
- **What changed.**
  - **Explorer** (`/worlds`, `web/static/worlds.js`, `viz/landscape.py`). Each showcase world's true yield is computed once per world and dial setting, on every ligand × base × solvent combination × a fine concentration × temperature grid. The grid is 21 points per factor, plus the real levels, so the real experiment grid lies on the surface. It is about 85,000 values, sent as 0.24 MB, and the browser slices it, so axes, held factors and hover respond instantly.
  - Continuous factors are drawn as smooth surfaces. Ligands, bases and solvents get separate slabs or blocks, with nothing drawn between two chemicals (Section 10), and can be ordered by any descriptor.
  - White dots mark the real experiment grid. The hover readout gives the full design and yield, and a 2D slice follows the cursor. Colour spans 0 to the world's best yield; height stays on the absolute 0–100% axis. Orbit, zoom and pan work by mouse and touch.
  - World tabs switch inline, and the old `/worlds/<n>` redirects to the explorer. Landscapes are cached per world, descriptor mode and dial setting (0.05 steps). `test_explorer_is_one_page_and_serves_the_true_landscape` checks the served values against `truth()`.
  - **Dials.** Sparsity is live (D-048). Roughness, noise, alignment and hidden phenomenon are shown disabled and labelled Phase 3, because they are P3.1 and not yet built. Building them early is the PI's call.
  - **Theme and pages.** Dark throughout, the guide included. The home page has the two main actions, four tiles, three steps, the equations in a fold-out and four headline numbers. The task table moved to Reports. The navigation shows where you are.
  - **Current results.** The home verdict, results charts and links follow the latest validation version (version 2) instead of being fixed to version 1. `export_results` exports the current version's validation and SBC.
  - Three.js is served same-origin from the checksummed copy (`/vendor/three.min.js`), so no inline script is needed.
- **Checked.** Headless Edge screenshots of the explorer (worlds 1–3), the home page, the results page and a 600 px layout; the script ran end to end. The Railway rehearsal passes: web dependencies only, no data folder, synthetic descriptors (D-062). All 256 tests pass.
- **Not done.** By-product and starting-material overlays need a species output from the engine for every structure. A formulation tab needs a formulation world on the site (Phase 2).

*PI request; Claude Code (design and build).*
**D-066 (27 Nov 2026). What-if parameters in the explorer: set the sliders, then Compute.** The PI asked why the explorer could not have sliders with a compute button. There was no good reason. A compute button removes the obstacle given in D-065 (no copy of the engine in the browser): the browser sends the settings, and the server rebuilds the world with the real engine.
- **Controls.** Each starts at the world's own value:
  - turnover, side-reaction and catalyst-decomposition rates, as multipliers ×0.05–×20 on k′ (the prior's ±1.5 sd in ln k spans about ×0.2–×4.5);
  - the three activation energies, 30–180 kJ/mol (the prior's truncation);
  - the reaction time, 0.25–96 h (24 h in the real data);
  - the strength of the descriptor effects (×0–2 on β and γ);
  - the strength of the unexplained per-level and per-pair effects (×0–2);
  - a steric gate: on or off, descriptor, threshold, width and direction.
  The sparsity dial is applied with the same button, so every change to the world works the same way. Factors (axes, held levels) stay instant, because the whole grid is already in the browser.
- **Server.** `viz.landscape.check_edits` refuses unknown keys and out-of-range values. `apply_edits` changes the world's prior parameters (no edits returns them unchanged, so the world is identical to the unedited one), and the dials are applied after. Each result is cached under a hash of its settings, so a setting computed once by anyone costs nothing again; only new computations count towards the per-address limit, raised to 150 an hour. A what-if world is a showcase world under other parameters. Episodes never use showcase seeds, so no hidden world is exposed.
- **Shareable links.** The address records the world and its edits (`/worlds?world=1&k_cat=4&gate=on…`), and opening it rebuilds that world.
- **Checked.** On World 1 with synthetic descriptors:
  | What-if | Best real experiment | Below 10% yield |
  | --- | --- | --- |
  | Unedited | 56% | 48% |
  | Turnover ×4 | 88% | 7% |
  | Gate on `vbur_min` | 56% | 69% |
  | 2 h reaction | 44% | 84% |
  | No unexplained effects | 32% | 50% |
  - Headless Edge rendered a what-if link (turnover ×4 with a gate): the four lowest-`vbur_min` ligands are switched off and the rest rise.
  - A race was found and fixed: on Windows, two requests writing the same cache file at once made the second fail on the rename. The loser now serves the winner's file.
  - `test_what_if_edits_rebuild_the_world_with_the_real_engine`; all 257 tests pass.

*PI request; Claude Code (design and build).*
**D-064, addendum (27 Nov 2026). Why the dial-0 worlds are easier: the diagnosis.** The PI asked for the cause in plain terms, and whether M9 tested the core or modified worlds. **M9 tested the core:** 12 dial-0 worlds (draw 0 of the first 20 random n_cal = 50 fits that were accepted), each measured once over the real 1,728-condition grid, like the real data. No dial or layer was on. Diagnosis only (failure protocol, step 1); nothing here feeds a fit, prior or structure choice.
- **The quantity that sets search effort** is how many conditions reach the target, 90% of the landscape's maximum. Random search needs about (N + 1)/(k + 1) tries.
  - Real grid: k = 18 (1.0%), almost all with one ligand (CgMe-PPh: 17 of the top 18, the last a near tie). That gives about 91 tries.
  - Worlds, as measured: median k = 62 (3.6%; range 15–160), spread over about 6 ligands. That gives about 27 tries.
  - The ratio, 0.30, matches M9's random-search ratio, so the failure is fully explained by the size of the near-best region.
- **Two causes, roughly multiplicative:**
  1. *Noise inflates the top* (noise-free k ≈ 40 → measured ≈ 62). The worlds' noise near the optimum has an sd of about 15 yield points (σ = σ_abs + σ_rel·μ; median σ_abs 3.2, σ_rel 0.16, up to 0.51). With the reported range capped at 100%, many good conditions are measured at 90–100% by chance. A reaction near full conversion cannot scatter by ±15 points. `sigma_rel` is set by its prior in 98% of fits (D-061), so this is the same noise problem as version 2's rejected fits.
  2. *The core's best region is broader than reality's* (real 18 → noise-free worlds about 40, 3 ligands). The model ties ligand behaviour to smooth descriptor trends, so ligands with similar descriptors share the top. A 50-point fit sees each ligand about four times, so it shrinks a "this ligand is exceptional" effect towards zero. The real landscape is a single hit ligand that its descriptors do not predict.
- **The sparsity dial narrows the top as intended** (same worlds, noise-free):
  | Sparsity | Near-best conditions | Ligands | Random-search tries |
  | --- | --- | --- | --- |
  | 0 | 40 | 3 | ≈ 45 |
  | 0.5 | 24 | 2 | ≈ 68 |
  | 1 | 13 | 1 | ≈ 124 |
  | Real grid | 18 | 1 | ≈ 91 |
  The dials can therefore make worlds as hard as reality, or harder. The core should still be realistic at dial 0, because every dial setting is measured from it.
- **Candidate fixes, for the PI** (each justified by chemistry and testable on calibration data or simulations, never by these scores):
  1. A noise model that shrinks towards 0% and 100%: scatter on the rate or logit scale, as the plan's process noise already does. This would also remove the noise ridge of D-061.
  2. Heavier-tailed ligand effects (Student-t instead of normal), so that one hit ligand can survive a 50-point fit. Checked by posterior predictive checks on calibration subsamples, and by SBC.
- **Still open:** why our GP-EI replay needs 32 experiments on the real grid against EDBO's published 18. It matters for the GP-EI ratio, not for the random-search one.

*PI question; Claude Code (diagnosis).*
**D-067 (27 Nov 2026). The plan's other dials, brought forward from Phase 3 (P3.1) at the PI's request.** The PI asked for every dial before the version 3 fixes. `noise`, `roughness`, `alignment` and `hidden` (hidden phenomenon) now join `sparsity` (Section 9.1). They are available everywhere dials are: `make_world`, episodes (API and Play), and the explorer, where each is set and applied with Compute.
- **At dial 0 nothing changes.** Measurement keeps the Phase 1 code path, the new terms draw from their own seeded streams, and validation, SBC and episodes replay identically. Each dial draws everything it needs whatever its setting, so a larger value extends the changes of a smaller one.
- **Constants the plan leaves open** (PI to review; P3.5 chooses the ranges):
  | Dial | Setting at 1 |
  | --- | --- |
  | Noise | Student-t₃ relative error, σ_rel × (1 + 4·dial) (plan); per-round offset sd 4 yield points; drift step 1.5 points per round; failed runs +10 points (plan); detector ceiling falling from 100% at 0.5 to 70% at 1; process noise sd 0.4 on each ln k′ |
  | Roughness | Matérn-3/2 field from 512 random Fourier features, length scales 1.5 and 0.5 in standardised units, shortened by 70% (plan); amplitude raised from the calibrated a₀ to 1.5 in ln k′; extra per-level and per-pair effects with sd half the added amplitude; independent fields on turnover and side reaction (plan) |
  | Alignment | each descriptor's effect flips sign on every process with probability 0.5·dial; above 0.3, descriptors swap roles (a joint permutation) with probability dial; above 0.5, the card shows anonymous level IDs |
  | Hidden phenomenon | operator "parallel pathway": a second productive route with two descriptor slopes, \|β\| in [0.75, 1.5], on which the gate does not act. It takes a share of turnover at the design centre of 10% to 60%, rising with the dial (Section 9.2 ranges). The layer is recorded in the world's identity; the card never mentions it. |
- **Three corrections found by measuring before reporting** (8 prior worlds, synthetic descriptors):
  1. *Alignment*, as first written, flipped each slope independently. That broke the coupling between turnover and the side reaction (D-034) and made some designs implausibly selective; near-best conditions rose from 79 to 263, so the world got *easier*. A descriptor's effect now flips on every process at once.
  2. *The hidden pathway* was first added on top of turnover. It is now a rate *share*: the routes split the turnover the world had at the centre, as the plan's operator specifies.
  3. *Both still widened the top in saturating worlds*, through extra variance in the rates. This is the mechanism behind M9 (D-064). A guard, `keep_top`, now applies to roughness and the hidden phenomenon: structural dials may move the good region and add local optima, but not enlarge the near-best region (designs within 90% of the best). If it grew, ln k′_cat of both routes is lowered by the smallest constant that restores the world's own count, and the shift is recorded in the layer.
- **Measured effect at dial 1** (median over the 8 worlds, against dial 0):
  | Dial | Near-best designs | Random-search tries | Local optima | Other |
  | --- | --- | --- | --- | --- |
  | Dial 0 | 79 | 22 | 12 | — |
  | Sparsity | 12 | 133 | 11 | — |
  | Roughness | 79 | 22 | 84 | mechanistic share 0.78 → 0.67, above the plan's 0.5 floor |
  | Hidden phenomenon | 52 | 40 | 22 | — |
  | Alignment | 40 | 43 | 13 | — |
  | Noise | truth unchanged | — | — | measured-versus-true rank ρ 0.98 → 0.81; failed or unreadable 4% → 13% |
- **Integration.**
  - Above alignment 0.5 the runner translates the card's IDs to real levels before measuring and scoring, and the agent's record and error messages never show a real name.
  - The explorer has live sliders for all five dials, and a "One measured round" view in which noise, failed runs (grey) and the ceiling are visible. Its summary gives the mechanistic share and, since it is the evaluator's view, the hidden layer.
  - The Play form offers all five dials. The explorer's world tabs are renamed "Catalysis 1–3", and the panel says they are three draws of the catalysis model, with the hydrogen-production world to come in Phase 2.
- **Tests.** `tests/test_dials_more.py`: same seed, same world; dial 0 equals the calibrated draw; noise blurs measurements and leaves the truth; roughness more than doubles local optima without enlarging the top; alignment flips trends and hides names above 0.5; the hidden layer is recorded and never on the card; anonymous names round-trip through an episode. All 267 tests pass. The Railway rehearsal passes, and headless Edge renders roughness 1, and the hidden phenomenon with noise 1 in the measured view.
- **Not yet done.**
  - The plan's second hidden-phenomenon operator, the role switch, comes with the operator library (P3.2).
  - The mechanistic-share floor of 0.5 is reported, not enforced, until P3.5 tunes it.
  - P3.5's choice of dial ranges, using GP-EI, random search and the correct-structure agent, remains to run.

*PI request; Claude Code (design, measurement and build).*
## D-068 (27 Nov 2026). Dial ranges: a preview of P3.5 with two of the three strategies

- **What ran.** `gymlab/audit/dial_ranges.py`, report `reports/phase3_dial_ranges_preview.md`. For each dial at 0.25, 0.5, 0.75 and 1 (and all at 0), on 8 prior worlds of the catalysis chemistry, GP-EI and random search (20 seeds each, 3,360 runs) look for 90% of the world's true best yield. They observe one measured round, with noise, failed runs and the detector ceiling. Success is judged on the true yield, so a lucky noisy reading is not rewarded (`gpei.py` gains a `truth` argument; M9's default is unchanged). Section 9.5's third strategy, the correct-structure agent, comes in Phase 4, so no range is chosen here. Prior worlds only: no real outcome is read.
- **The worlds differ more than the dials.** At dial 0 the share of the pool within 90% of the best is 0.3–0.6% in worlds 1–3, 3.9% and 9.1% in worlds 4 and 6, and 31–65% in worlds 5, 7 and 8. In the last three, any strategy lands near the best within the first batch of five, so no dial except sparsity can show an effect there. For comparison, random search on the real grid needs 68 experiments (M9), a near-best share of about 1%. Pooled medians hide this, so the report gives each world and its near-best share. This is M9's finding again (D-064), from prior worlds: many core worlds are too easy, and the cause is the saturated top, not the dials.
- **Effects on the worlds that can show them (1–4, 6).**
  - Sparsity makes every world harder for both strategies (random needs 2–4 times more experiments at dial 1), and random/GP-EI rises from 1.5 to 3.9: it keeps discriminating.
  - Noise slows GP-EI (world 1: 25 → 40; world 2: 58 → 90; world 3: 25 → 38) and, by construction, leaves random search unchanged. On world 2 GP-EI becomes no better than random.
  - Roughness slows random search on worlds 1–3 at some values (world 1: 108 → 235 at 0.5) and GP-EI on world 3 at 1 (25 → 58).
  - The hidden phenomenon makes world 2 much harder (random never reaches the target at 0.75 and 1) and world 6 slightly.
- **Defect found and fixed: alignment widened the top.** Without a guard, flipping descriptor trends enlarged the near-best region of worlds 2 and 3, so random search became 4–8 times *faster* (world 3: 230 → 30). Alignment now passes through `keep_top`, as roughness and the hidden phenomenon do (D-067); the 640 alignment runs were redone and the unguarded ones kept in `data/processed/dial_ranges/runs_alignment_unguarded.jsonl`. After the fix, random search needs at least as many experiments as at dial 0 on every world except world 2 at 0.5–1 (82 → 100, harder) and world 4 (unchanged). Test: alignment 1 never enlarges the near-best count (`tests/test_dials_more.py`).
- **Consequences.**
  - P3.5 should screen worlds before judging dials: a world whose near-best share is far above the real grid's cannot discriminate between strategies. Proposed: report the near-best share with every world (explorer, D-069) and let the version 3 noise and ligand-tail fixes (ideas 1 and 3 in the guide's list) bring dial-0 worlds closer to the real grid.
  - The success measure here only asks whether an experiment *landed* near the best. Noise matters more for whether the agent *knows* it did; the evaluator's Finding score (Section 11.2) covers that and should be added when the correct-structure agent arrives.

*Claude Code (design, run and report).*

## D-069 (27 Nov 2026). The explorer's worlds: PI decisions, the version 2 reference fit, and core-world credentials

- **PI decisions (27 Nov).** Asked how the explorer should grow (any seed, new ligands, solvents and substrates), the PI decided:
  1. **Core worlds** come from the reference fit (all 1,728 Shields points), with prior worlds as a toggle.
  2. **Kraken descriptors may be used on the public site**: the descriptor table is published with the paper (Gensch et al., *J. Am. Chem. Soc.* 2022, 144, 1205–1217, SI archive `ja1c09718_si_002.zip`). This settles the open question of the kraken data card (Sections 3.4 and 4.4) and lifts D-062's reason for synthetic descriptors on the site. The repository rule stands: kraken-derived tables are never committed, so the site needs them delivered another way (to do).
  3. **Substrates** enter as a labelled invented layer, with a dial for Tanimoto proximity limited to close analogues, so that they plausibly behave like the Shields substrates. The purpose is decontamination: structures that differ from the Shields paper's, so that a language-model optimiser cannot recognise the published reaction (plan, R4).
  4. **Solvents.** The model's solvent descriptors change to ones the Lapkin set provides (Amar, Schweidtmann, Deutsch, Cao and Lapkin, *Chem. Sci.* 2019, 10, 6697–6706, CC BY 3.0, p. 6697; 458 solvents with CAS numbers, dielectric constant, dipole moment, melting and boiling points and COSMO-RS hydrogen-bond moments, but no Kamlet–Taft β). This changes the model, so it joins version 3, which needs its own definition, sign-off and validation run (failure protocol, Section 7).
- **The version 2 reference fit did not converge, and was not reported.** P1.8's reference fit (`sensitivity reference --version 2`, seed 20261126) ran on 27 Nov at 13:00 and was not accepted: R̂ 2.41, bulk ESS 5, no divergences. The P1.8 row of the validation log (written the same day) omitted it; a row now records it. Two reruns with the same seed (deterministic: identical diagnostics) now record the worst parameters and each chain's log density:
  | Chain | Mean log density (sd) | α side | E side (kJ/mol) | E decomposition | decomposition order |
  | --- | --- | --- | --- | --- | --- |
  | 1 | 5,047 (9) | +3.7 | 77 | 50 | 0.83 |
  | 2 | 5,014 (9) | −4.2 | 38 | 112 | 0.14 |
  | 3 | 5,013 (9) | −4.2 | 38 | 112 | 0.15 |
  | 4 | 5,054 (9) | +3.3 | 93 | 63 | −0.54 |
  - **Reading.** Chains 2 and 3 are trapped in a local mode about 35 log-density units below chains 1 and 4: a slow side reaction with a hot-activated catalyst death, against a fast side reaction with a cooler one. With final yields only, both explain the lost yield, but not equally well. Within the better region, chains 1 and 4 still disagree on the decomposition's descriptor slope (β[2, 1]: 5.2 against −4.1) and order: the decomposition is weakly identified once the side reaction takes the loss.
  - **Consequence.** No fitted-model worlds yet: the explorer's "Fitted to Shields" switch is disabled. Candidate remedies, for version 3's definition (not adopted): informative priors that separate the side reaction from catalyst death (an order and activation energy for decomposition from the literature); several initialisations with a pre-registered rule for discarding chains far below the best log density; or fixing the decomposition's descriptor slopes at zero. The 50-point fits face the same geometry with less data: part of version 2's 37 rejections may come from it as well as from the noise ridge of D-061 (not yet checked).
- **Explorer, first stage (built).**
  - Any seed from 1 to 999,999 opens a core world (a prior draw until a fitted posterior exists); episodes use seeds from 1,000,000, so a world anyone can view is never one an agent is scored on. Seed box with *Open* and *Random world*; the address bar holds the seed, dials and edits.
  - **Is this core world realistic?** Below the landscape, `/api/v1/worlds/<seed>/core` (`gymlab/viz/core.py`) compares the dial-0 world with the real grid: the per-world parts of D-051's plausibility rules (dead, saturated), the inactive share, the near-best share and count, the experiments random search needs to land near the best (exact, from the hypergeometric distribution: 65 on the real grid, against 67.5 simulated in M9), the M10 fingerprint of one measured round, and the mechanistic share. A verdict says whether the world's target is comparable with the real one, or more than three times larger or smaller. The page says that one world cannot be validated; validation tests the procedure.
  - The real grid's statistics are exported once (`export_results.export_real_grid`, `reports/data/real_grid_v2.json`, no yields): 18 of 1,728 designs (1.0%) within 90% of the best, 53% below 10%, fingerprint as M10. Landscape statistics on real data are allowed after Phase 1 validation.
  - The viewer cache keeps at most 4,000 results; the oldest are removed beyond that.
- **Still to build, in order:** kraken ligands on the site (delivery of the table, a picker that flags ligands outside the 12 Shields ligands' descriptor hull: half of kraken's 1,558 phosphines lie inside it on the model's two ligand descriptors); version 3's definition, including the solvent descriptors and a remedy for the reference fit (STOP for sign-off); the substrate analogue layer.

*PI decisions; Claude Code (diagnosis, design and build).*

## D-070 (27 Nov 2026). Kraken ligands on the website: installing the table, and worlds with a chosen ligand set

- **Getting the table onto the site (PI chose option a).** The kraken-derived `phosphines_v0.csv` is never committed (D-021), so it travels once from the PI's computer to the site's data volume:
  - `POST /admin/phosphines` is off unless the service variable `GYMLAB_ADMIN_TOKEN` is set, checks the bearer token in constant time, allows 10 attempts an hour per address, and accepts only the exact table whose SHA-256 is pinned in `gymlab/descriptors/lookup.py` (line endings normalised). A leaked token can therefore install nothing else. The route has its own 4 MB limit; the site's default stays 64 KB.
  - `python -m gymlab.web.upload_phosphines <site>` checks the local table against the same checksum and sends it. Step 6 of `docs/deploy_railway.md` gives the PI's steps.
  - The `Dockerfile` now sets `GYMLAB_SYNTHETIC_DESCRIPTORS=auto` and `GYMLAB_PHOSPHINES=/app/data/descriptors/phosphines_v0.csv`: new worlds use the real descriptors once the table is there and synthetic ones until then, and the pages say which. `=1` still forces synthetic; unset (research use) still fails loudly on a missing table.
  - **Episodes keep their descriptors.** Each episode records the descriptors it started on; an episode begun on synthetic descriptors keeps its world after the table is installed. Episodes stored before this change are read as synthetic on the site and real elsewhere, the only modes each could have had.
- **A world with a chosen ligand set** (`gymlab/worlds/ligands.py`). The explorer may replace a world's 12 ligands with 2 to 16 kraken phosphines (`?ligands=kraken:…`).
  - The model sees a ligand through its two descriptors (vbur_min, vmin), standardised with the catalogue-wide median and IQR as every level is, and through its own structured residual. Everything else of the world is kept.
  - A kept ligand keeps its residual and its row of the ligand × base residual. A new ligand draws both at the world's own scale τ, seeded by the world seed and its kraken entry, so it behaves the same in any set within that world. τ is now stored with each world's parameters (`WorldParams.residual_tau`, from the prior draw or the posterior draw).
  - New ligands are named by their kraken entry, which reveals nothing about the published reaction (plan, R4). Kept Shields ligands keep their names.
  - **Limitation.** The roughness dial's per-level terms follow the slot, not the ligand, so a swapped ligand inherits its slot's bumps; its descriptor-based field follows the ligand. Recorded rather than fixed, because roughness is meant as random ruggedness.
  - **Inside or outside.** 783 of kraken's 1,558 phosphines lie inside the convex hull of the 12 Shields ligands on the two descriptors. The picker marks the others "outside: extrapolation". The model's linear free-energy terms extrapolate there without any data behind them.
- **Explorer.** A Ligands section: a map of all 1,558 phosphines on the two descriptors, with the Shields outline, the Shields ligands and the current set marked. Clicking picks a phosphine and shows its SMILES, values and inside/outside status. *Add*, remove, *12 new, inside* (none of them a Shields ligand) and *Shields 12* change the set, and Compute rebuilds the world; the address keeps the set. The core-world table compares the world with the real grid as before, and notes how many of its ligands lie outside the Shields range. `GET /api/v1/ligands` serves the map (published with the PI's agreement, D-069).
- **Tests.** `tests/test_ligands.py`: the catalogue; the original 12 reproduce the world exactly; kept ligands keep their residuals; a new ligand's residual is the same in any set; dials apply on top; sets are checked. `tests/test_web.py`: the picker's catalogue, worlds and checks; with `auto` the site starts synthetic, refuses no token (404), a wrong token (403) and the wrong bytes (400), installs the pinned table (201), switches new episodes to real descriptors and leaves a running episode's world unchanged.

*PI decision (option a); Claude Code (design and build).*

## D-071 (27 Nov 2026). Version 3 of the Shields model: proposal written, awaiting sign-off (STOP)

- **What.** `reports/phase1_version3_proposal.md`, for the PI's decision; nothing implemented or run. Five changes: (1) solvent descriptors dielectric and Lapkin's hydrogen-bond-acceptor area (PI decision, D-069); (2) noise σ(μ) = σ_tot·√(w + (1 − w)·4p(1 − p)), shrinking towards 0% and 100% with one scale and one share; (3) Student-t (ν = 4) ligand effects, only if the chemical argument suffices on its own; (4) a pre-registered multi-start procedure for the reference fit (development world only); (5) bookkeeping (R̂ rounding, M3 flags by count).
- **The rule applied.** Section 7 forbids justifying a change by validation scores. M9 and the reference fit read the full grid, so the proposal gives each change a justification that stands without them, and says where each idea came from. Two consequences:
  - Change 3's origin (M9's diagnosis) does not count.
  - The reference fit's multimodality is met by a procedure for the development world, not by a model change. All 22 rejected 50-point fits of version 2 had R̂ ≤ 1.05, so there is no calibration-subsample evidence of trapped chains.
- **Addendum to D-069's reading.** The reference fit's chains also disagree on the sign of the turnover and side-reaction slopes on Kamlet–Taft β (β[0, 5]: −2.4 against +2.1; β[1, 5]: −3.2 against +2.6). With four solvents, an intercept, two solvent slopes and a residual per solvent are close to unidentifiable. That is a structural fact and holds whatever the data say. Swapping β for HBA keeps the structure. The proposal states this, and that the plan's dielectric-only variant would weaken it, without proposing it against the PI's choice.
- **Lapkin coverage, checked.** The four Shields solvents are in the Lapkin set by CAS number. On the 22 catalogue solvents present in both, HBA and β have rank correlation 0.71 (dioxane: high HBA, low β; alcohols the reverse). On the Shields four the order is the same, but butyl acetate and DMAc become nearly equal (1.78 against 1.84).

*Claude Code (proposal); PI sign-off pending.*

## D-072 (27 Nov 2026). The substrate dial: real analogues, invented effects

- **PI request (D-069).** Substrates enter as a labelled invented layer, with a dial for Tanimoto proximity limited to close analogues, so that a language-model agent cannot recognise the published reaction (plan, R4) while the world still behaves much like the original.
- **Analogues** (`configs/chemistry/substrates/shields_direct_arylation.yaml`, `gymlab/worlds/substrates.py`). Each role names the original molecule, the card entry it replaces, a reaction SMARTS and forbidden patterns:
  - **Aryl bromide** (original 1-bromo-2-fluorobenzene, `limiting_reagent`): exactly one aryl C–Br; no other C–Cl or C–I (a second oxidative-addition site), no free O–H, N–H or S–H, no aldehyde.
  - **Heteroarene** (original 1-methyl-1H-imidazole-4-carbonitrile, `coupling_partner`): an N1-alkyl imidazole with a free C5–H, the arylated site; no C–Br or C–I (self-coupling), no N-fluoroalkyl, no free O–H, N–H or S–H, no aldehyde.
  - **Enumeration:** up to two edits of the original, with RDKit, from 14 common substituents. An edit adds a substituent to an aromatic C–H, or replaces or removes a substituent branch in one step, so an N-alkyl stays an N-alkyl. Atoms carrying a map number in the SMARTS (the reacting atom; the C–Br) are never edited, and an analogue may have at most 6 more heavy atoms.
  - **Result:** 1,272 aryl bromides and 328 imidazoles, with Morgan (radius 2, 2,048 bits) Tanimoto similarity to the original. The library is GymLab's own enumeration, so it is committed (`…_library.csv`) and the website reads it without RDKit.
- **Similarity scale.** On molecules this small one extra substituent already gives about 0.5–0.6 (for example 1-bromo-2,3-difluorobenzene 0.60; N-ethyl, N-isopropyl and N-tert-butyl imidazoles 0.55), and most two-edit analogues fall below 0.3. The dial therefore targets 0.60 just above 0 and 0.35 at 1. A world draws one analogue per role within ±0.05 of the target, or among the 3 nearest if the band holds fewer, seeded by the world seed.
- **Invented effects** (recorded in the layer; never on the card):
  - Two computed descriptors per role at the reacting atom, standardised over the role's library (median, IQR): the Gasteiger charge (electronic) and the heavy atoms of the substituents on its ring neighbours (steric).
  - Turnover's ln k′ shifts by Σ b·Δd (b ~ Normal(0, 0.5)) plus a residual Normal(0, 1.0·(1 − T̄)), T̄ being the pair's mean similarity. The side reaction gets its own residual Normal(0, 0.5·(1 − T̄)).
  - The aryl bromide's steric change couples to the catalyst component's first descriptor (here `ligand.vbur_min`), c ~ Normal(0, 0.4), so the best ligand can move with the substrate.
  - The effect sizes are conventions chosen for this layer, not estimates. The layer passes through `keep_top`, as the structural dials do (D-067), so it never enlarges the near-best region.
- **The agent's view.** The card's `limiting_reagent` and `coupling_partner` become the analogues' SMILES: the agent knows its substrates, as a chemist would, but not their effects. The explorer's summary shows the layer as "invented" with its effect sizes (evaluator's view). The dial is applied first, before alignment, because it changes the chemistry itself. It works in the explorer, Play and the API.
- **What it does, on prior worlds 1–3.** Rank correlation with the dial-0 world 0.94–1.0; the best ligand moved in one of six cases; the near-best count fell or stayed (10 → 2 in one world, where turnover slowed). Close analogues behave much like the original, as asked.
- **Tests.** `tests/test_substrates.py`: the originals are in the library and a sample of analogues meets each role's SMARTS; same seed, same world; the layer is recorded and marked invented; the card names the analogues and not their effects; the near-best region never grows; similarity falls as the dial rises; the coupling makes the effect differ between ligands. `tests/test_web.py`: the dial through the explorer API, Play and an episode's card.

*PI request; Claude Code (design and build).*

## D-073 (27 Nov 2026). Code review (Gemini), the mechanistic-share gap, the one-hot ablation and the corrected GP-EI

- **The review.** The PI passed on a review by Gemini. Each concrete claim was checked in the code before any change. Confirmed and fixed, with tests in `tests/test_review_fixes.py`:
  - **Real names leaked from the API.** Above alignment 0.5, `POST /api/v1/episodes/<id>/rounds` returned the round with real names; only `GET` anonymised them. The reply now goes through `shown_rounds`.
  - **Two simultaneous rounds could overrun the budget.** Load, play and save now run under a lock per episode. The site runs one process with four threads, so a thread lock suffices.
  - **The Finding score.** It depended on the order of designs within a batch, and averaged regret over the experiments run instead of over the budget (Section 11.2 says "the area under r_n over the budget"). Hits did not merge near-duplicates (Section 11.2: one grid step). An empty episode returned no best. Each experiment now gets its batch's best; the area runs over the budget, with the last regret carried to unused experiments; hits merge within one grid step; an empty episode reports `None`.
  - **The card carried no descriptors.** Section 9.1 says descriptors "stay available" above alignment 0.5. Each level's standardised descriptors are now on the card, under the names the card shows.
  - **M9 and P1.9 dropped screened gates** when rebuilding a structure (`sensitivity.structure_of` is now used). No version 2 fit kept a gate, so no result changes.
  - **The dial study read noise in one round** (D-068), so drift and round offsets never acted. GP-EI now reads each batch in its own round.
  - **The site.**
    - The home page now states M9's failure beside M1–M8's pass (CLAUDE.md: never soften a failed result).
    - Play no longer calls a prior world "calibrated".
    - Server error messages are inserted as text.
    - The viewer cache holds at most 1,500 files.
    - The guide has a link back to the site.
    - The STOP 1 summary follows the current version, states M9's verdict and the reference fit's convergence, and no longer reports version 1's partial counts.
- **Confirmed, left for version 3** (they change the validated procedure; `reports/phase1_version3_proposal.md`, change 7):
  - k-fold scoring for gates the screen proposes;
  - M3 on validation rows beside the full-grid M3;
  - censoring that matches the readings;
  - one mechanistic-share definition.
- **Partly outdated.** The viewer cache was already capped (D-069). The gate-scoring flaw is optimism within the calibration data, not a leak of validation data.
- **The mechanistic-share gap (the review's main point), confirmed.** Three definitions exist; under each, calibrated version 2 worlds sit far below the plan's 0.5 and far below the prior worlds the site uses:
  - including temperature and concentration: 0.33 against 0.75;
  - descriptors only: 0.19 against 0.59;
  - on ln yield: 0.24 against 0.60.

  Decomposition over the 38 accepted fits, from fitted parameters and the design grid only:
  - the ligand's own correction carries 53% (one draw) to 68% (posterior mean) of ln k′_cat's variation;
  - within the ligand effect, vbur_min and vmin explain 7–13%;
  - base and solvent effects are 72–88% descriptor-explained, but with four levels each that is nearly automatic.

  The PI made the ligand description the central aim of version 3 (change 6: a descriptor-structured ligand correction over a richer pre-registered kraken set, and richer slopes offered to each subsample's selection under shrinkage).
- **One-hot ablation (D-049's control),** run as the sensitivity variant `no_descriptors` on the 20 P1.8 subsamples, logged before it ran. All descriptors removed: 17 of 20 fits accepted. M1 0.73 (version 2: 0.72), M2 0.40 (0.42), M5 0.90 (0.89), M6 0.91 (0.91), M4 13.4 (13.8), M3 in the top 5% 53% (58%). At 50 experiments the descriptors add nothing measurable to the predictions. Because it reads validation scores, it is reported and not used to justify version 3's change; the design argument and the decomposition do that.
- **GP-EI corrected.** The old model was a bare Matérn 5/2 ARD kernel without priors on unscaled inputs, with failed fits silently kept. It is replaced by BoTorch's standard SingleTaskGP: dimension-scaled lengthscale priors, inputs scaled to [0, 1] over the pool, failed fits counted. The old model stays available as `legacy`, for the D-064 and D-068 numbers. M9 was rerun with it (logged before it ran; `m9_runs_default.jsonl`, `m9_default.md`): real grid 30 experiments (legacy 32.5), worlds 15 (15), random search 68 against 20; 0 failed fits in 650. M9 still fails, so the optimiser was not the cause; the worlds' broad best region is. The version 2 report's M9 stands as run.
- **P1.9 not run.** The PI asked for it, but it is built on the reference fit, which did not converge (D-069). It is also the one-time test of the ligand extrapolation version 3 will change, so running it now would let test data shape version 3. The proposal asks the PI to confirm that it waits for the final model.

*Gemini review via the PI; PI requests; Claude Code (checks, fixes, runs and proposal).*

## D-074 (27 Nov 2026). PI decisions: P1.9 waits; the end-to-end slice waits for version 3's worlds; its scope

- **P1.9 waits for the final model.** The extended test runs once, on version 3's final model, after a converged reference fit (D-073).
- **The end-to-end slice waits for version 3.** It plays calibrated worlds only once a converged reference fit exists; version 2's 50-point fit draws are not used as playable calibrated worlds.
- **Scope of the first slice.** Finding, Learning, Mechanism, Speed and Reasoning (Section 11.2), with random-search and GP-EI agents playing through the episode runner. Mechanism and Speed are first scored against all true links, labelled as such. The correct-structure agent and identifiable links (Section 11.3) follow as the second step.
- **Next.** Version 3's sign-off (`reports/phase1_version3_proposal.md`, decisions 1–7) is the step everything else waits on.

*PI decisions.*

## D-075 (27 Nov 2026). Version 3 approved; build order and test chain

- **PI decisions** on `reports/phase1_version3_proposal.md`: "yes to all".
  - Change 1: solvent descriptors dielectric and HBA from the Lapkin set.
  - Change 2: the bounded noise form.
  - Change 3: Student-t ligand effects.
  - Change 4: the reference-fit procedure.
  - Change 5: bookkeeping.
  - Change 6: the ligand description, 6a, 6b and 6c. The ROBERT-style pipeline (unsupervised curation over kraken; principal-component representatives, 22 at 90% of the variance; a horseshoe selection inside each subsample, with no fixed number) is approved, as a deviation from Section 4.2's three candidates per class.
  - **The 0.5 mechanistic-share floor applies to calibrated core worlds.**
  - The data-requirements study, both arms, **run after version 3 is built** (PI). Arm B sets the horseshoe's prior expectation of active descriptors before version 3's SBC and validation.
  - Change 7: the protocol corrections.
  - P1.9 waits for the final model (D-074).
- **Build order** (one commit and tests each; nothing is fitted on real data until step 8):
  1. **Catalogue v1.** Kraken's principal-component representatives (`descriptors/pca_select.py`; `phosphines_v1.csv`, git-ignored, with a new pinned checksum for the website upload). Lapkin's solvents (dielectric, HBA), scaled over its 458 solvents; only the catalogue's own solvent values and the scaling are committed, as for v0.
  2. **Noise and censoring.** σ(μ) = σ_tot·√(w + (1 − w)·4p(1 − p)) in the likelihood and in the world's measurement. Censoring at the same thresholds as `measure()`. Priors for σ_tot and w set by the universal prior predictive rules (D-051).
  3. **Student-t (ν = 4) ligand effects**, in the model and in prior worlds.
  4. **The horseshoe on the ligand slopes** (regularised horseshoe), over the 22 candidates. Its prior expectation of active descriptors is a placeholder until Arm B sets it.
  5. **The descriptor-structured ligand correction (6a):** a Gaussian-process correction over the candidates, plus a small independent one.
  6. **Protocol corrections:**
     - k-fold scoring for screened gates;
     - M3 on validation rows beside the full-grid M3;
     - one mechanistic-share definition, reported for the parametric and the structured parts;
     - unrounded R̂;
     - M3 sensitivity flags by count.
  7. **The reference-fit procedure:** 20 optimiser starts, 8 chains, and the split-chain rule.
  8. **Pre-registration and the test chain.**
     - Configuration version 3, priors SHA-256, catalogue v1 and commit are logged first.
     - Then: prior predictive check → Arm B (simulated worlds) → the horseshoe prior fixed from Arm B → SBC (100) → validation (100 subsamples plus Arm A's learning curve to 800 points) → P1.8, with the reference fit under the new procedure → M9 and M10 → the dial study on version 3 worlds.
- **The website** keeps working throughout: with no tables installed it builds synthetic descriptors for whatever the configuration lists. Once catalogue v1 is in, the kraken upload (Step 6) uses the new table and checksum.

*PI decisions; Claude Code (plan).*

## D-076 (27 Nov 2026). Version 3 build: steps 1–7 done; what step 8 must do

- **Done** (each with tests; version 2 unchanged throughout; 292 tests pass):
  1. **Catalogue v1** (`824d613`). 20 kraken representatives, one medoid per correlation cluster, the cluster count set by the components for 90% of the variance. Jolliffe B4 picked one property twice in a test and was replaced. Plus Lapkin's solvents (dielectric, HBA).
  2. **Bounded noise and matched censoring** (`7df995c`; `calibrate/noise.py`; priors `noise.form: bounded`).
  3–5. **Student-t ligand corrections, the horseshoe and the GP correction** (`cede2b8`). Priors keys: `random_effects.heavy_tail`, `beta.horseshoe`, `random_effects.gp`. New kraken ligands inherit the GP part.
  6. **Protocol corrections** (`aaa31cc`), keyed to configuration version ≥ 3. The canonical mechanistic share is `worlds/dials.descriptor_share`; `protocol.mechanistic_share` uses the same definition on posterior means.
  7. **The reference-fit procedure** (`8382a5f`; `sensitivity.reference_procedure`).
- **Step 8, still to do.**
  - **Configuration version 3, in place** (as for version 2, D-052): `version: 3`, `catalogue: v1`, the 20 ligand representatives (`docs/descriptor_catalogue_v1.md`) and solvent `[dielectric, hba]`. Kraken's `vbur_vbur_min` replaces v0's `vbur_min` in the literature signs, the literature gate and `alternative_descriptors`.
  - **Code and tests that still assume version 2's names:** `worlds/ligands.catalogue` must read `phosphine_table(config.catalogue)`. The tests naming `ligand.vbur_min` or `("vbur_min", "vmin")` must be updated.
  - **Version 3 priors:** `noise.form: bounded` (σ_tot log-normal, w beta, set so that D-051's rules pass); `heavy_tail: {ligand: 4}`; `gp: {factor: ligand}`; `horseshoe: {factor: ligand, p0: placeholder}`.
  - **Then the chain:**
    1. the prior predictive check (D-051);
    2. Arm B (a new `audit/data_requirements.py`, simulated worlds), which sets p0;
    3. pre-registration (validation log: commit, configuration version, priors SHA-256, catalogue v1, seeds);
    4. SBC (100);
    5. validation (100 subsamples plus Arm A's learning curve to 800);
    6. P1.8;
    7. M9 and M10;
    8. the dial study.
  - **The website:** a new pinned checksum for `phosphines_v1.csv` (upload Step 6).

*Claude Code (progress record).*
- **Update (D-076, later on 27 Nov).** The schema now allows more than three descriptors for a component only with `selection: horseshoe` (`e43dc5f`). The configuration switch to version 3 was tried and works:
  - version 3 and catalogue v1;
  - the 20 ligand candidates, plus `selection: horseshoe` on the ligand;
  - solvent `[dielectric, hba]`;
  - `vbur_vbur_min` in the literature signs, the literature gate and `alternative_descriptors`;
  - priors: `noise.form: bounded` with `sigma_tot_lognormal {log_mu: 1.386, log_sd: 0.7}` and `noise_w_beta {a: 2, b: 12}`, `heavy_tail {ligand: 4}`, `gp {factor: ligand}`, and `horseshoe {factor: ligand, p0: 2, slab_df: 4, slab_scale: 1.0}`.

  It was reverted before committing because 25 tests assume version 2's names or version number (test_ligands, test_web's kraken and what-if tests, test_config_schema, test_validate's version check, the threshold-screen tests, test_rates, test_catalogue and others). Next session: reapply the switch, update those tests and `ligands.catalogue` (catalogue version), then run the test chain.

## D-077 (27 Nov 2026). Configuration version 3 switched on; what the switch needed; three findings for the PI

- **The switch (D-076's list), in place.** The configuration has `version: 3` and `catalogue: v1`. The ligand has the 20 representatives with `selection: horseshoe`, and the solvent has `[dielectric, hba]`. `vbur_vbur_min` is used in the literature signs and in the literature gate. The priors are as D-076 lists them; the horseshoe's `p0: 2` is a placeholder until Arm B. Version 2's configuration and priors stay in git history (`f6b3c4f` and earlier).
- **Code the switch needed** (with tests; 25 tests updated):
  - **Ligand catalogue.** `worlds/ligands.catalogue` reads the table of the configuration's catalogue version, not v0's.
  - **"Inside" for kraken ligands.** With 20 descriptors and 12 ligands the convex hull is flat (12 points span at most 11 dimensions), so `Delaunay` fails and no other ligand could lie inside. Where the descriptors are at least as many as the reference ligands, a ligand now counts as inside when every descriptor lies within the original ligands' range. The hull is kept otherwise, so version 2 is unchanged. On v1, 133 of 1,558 kraken phosphines are inside; v0's two-descriptor hull held 783.
  - **The explorer's ligand map.** It shows the first two principal components of the 20 standardised descriptors, with no outline, since the outline is no longer the region. Picking a ligand shows on how many descriptors it lies outside the Shields range. With two descriptors the map is as before.
  - **Website table.** Each catalogue version's table has its own pinned SHA-256 (v1: `f0029c5d…`, docs/descriptor_catalogue_v1.md).
    - The upload endpoint installs a pinned table at its version's path, beside v0's.
    - "auto" mode turns real once the table of the playable configuration's version is installed.
    - `upload_phosphines` sends the configuration's version by default.
    - **Step 6 of the website set-up must be repeated with v1.** Until it is, the site serves version 3 worlds on synthetic descriptors.
    - Episodes stored before deployment rebuild their world from the current configuration (an episode stores seed and dials, not parameters), so an unfinished episode changes world on deployment; finished episodes keep their stored scores.
  - **Sampler bug, fixed.** In prior worlds the horseshoe overwrote every slope of the ligand, including the slopes the configuration signs. So a "literature" world could contradict its own signs. The model applies the signs after the horseshoe. Signed slopes now keep their signed draw, and the side process's slopes respect the zero mask, as in the model. Version 3's default worlds are unchanged (they sign nothing).
  - **P1.9's new ligands.** The extended test drew new ligands' standardised effects for `re_ligand*` only, as standard normals. Version 3 needs:
    - Student-t (ν = 4) draws for the ligand's own correction;
    - draws for the GP latent `gp_raw_ligand`, with the stored GP values recomputed over all 14 ligands.
    
    With the new ligands last, the Cholesky factor's leading block is the 12 originals' own factor. So their GP values stay as fitted and the new ones are draws conditioned on them (`validate/extended.extend_new_levels`, tested). Without this, P1.9 would have failed on a 12-value latent in a 14-ligand GP.
  - **Substrate dial.** The coupling used "the catalyst component's first descriptor" (D-072), which v1 makes an electronic one (`nbo_lp_P_e_boltz`). The substrate spec now names it: `couples_to: ligand.vbur_vbur_min`. This keeps D-072's steric-to-steric coupling.
  - **Alternative descriptors (P1.8's `alt_descriptors` variant).** `homo` is not in catalogue v1, whose table holds only the 20 representatives, so D-076's `[vbur_vbur_min, homo]` would have failed when P1.8 ran. I proposed a fixed pair `[vbur_vbur_min, nbo_lp_P_e_boltz]` with version 2's Normal slopes in place of the horseshoe. **The PI dropped the variant for version 3 instead (D-078).** The configuration lists no alternative set, and P1.8 skips the variant.
- **Findings, open, for the PI before pre-registration.**
  1. **The activity-cliff screen has no power on the ligand.** Its permutation test (D-047) takes the maximum MCC over all screened descriptors as its null, shuffling among the 12 ligand levels. A shuffle reproduces a perfect split of k active ligands in 12 with probability about 1 − (1 − 2/C(12, k))^K for K descriptors. With K = 20 that is 0.04 for k = 6, 0.08 for k = 4 and 0.17 for k = 3, so even a perfect cliff reaches p < 0.05 only if it splits the ligands about evenly. Checked on the screen's test data: a perfect cliff on 7 of 12 ligands gives p = 0.004 with one descriptor screened, 0.01 with two (version 2) and no nomination with 20. Base and solvent have four levels, below `MIN_LEVELS = 8`, so version 3 with `threshold: {on: auto}` in effect proposes no gates. The options all change the model, so none is applied:
     - (a) keep it, with gates off in practice;
     - (b) screen only a pre-registered subset, such as the steric representatives;
     - (c) screen the horseshoe's leading candidates inside each fold.
     
     The mechanics test now screens only the planted descriptor.
  2. **Mechanistic share of version 3's prior worlds.** Over 200 prior worlds (placeholder p0 = 2, real v1 descriptors), the descriptor share (`descriptor_share`, D-076) has median 0.72 and 10th percentile 0.27; 30.5% fall below 0.5, or 12.5% with conditions included. D-075 applies the 0.5 floor to calibrated core worlds, so this breaks no rule. It bears on p0 (Arm B) and on the prior predictive check.
  3. **The roughness dial can push a world below the floor.** At dial 1 it took a world with synthetic descriptors from 0.98 to 0.495 (seed 6, share with conditions). The plan says a world below the floor is rejected (Section 9.1, "tune in Phase 3"); the dial never checks. The options are to cap the dial's added amplitude at the floor or to reject such worlds; this is for the dial study. The test `test_roughness_keeps_a_world_that_meets_the_floor_above_it` is a strict expected failure until then.
- **The priors hash no longer depends on the checkout.** `prior_predictive.priors_sha256` hashed the raw file. That was the Windows working copy with CRLF endings, while the repository stores LF, so the report's freshness test could not pass on a Linux checkout. It now normalises line endings, as `lookup.table_sha256` does for the kraken tables. Version 2's logged `c412302db220…` is the CRLF hash; normalised it is `2e70c5ba5d19…`. Version 3's priors with p0 = 2 hash to `a1a93e76b926…`. The rerun with the same seed changed only the hash line of the report.
- **Noted, not changed.** D-051's rule puts the deactivation slopes on the catalyst component's descriptors, which are now the 20 ligand candidates, under the same horseshoe. In version 2, six free deactivation slopes formed ridges (D-036). The SBC will show whether 20 shrunk ones do.

*Claude Code (switch, fixes and findings). The PI decided the alternative set and finding 1 in D-078; finding 3 waits for the dial study.*

## D-078 (27 Nov 2026). PI decisions on D-077: Arm B's rule for p0, gate screening on the selected descriptors, no alternative set

- **Prior predictive check with the placeholder p0 = 2: pass** (`reports/phase1_prior_predictive_shields_direct_arylation.md`, 500 draws, no outcome data read).
  - Dead worlds: 2.2% (limit 10%).
  - Saturated worlds: 0%.
  - Inactive share between the 10th and 90th percentiles: 2.7% to 75.1% (limits: at most 25% and at least 50%).
  - Version 2 gave 1.8%, 0% and 0.7% to 76.3%.
  
  The check is rerun once Arm B fixes p0, because the priors file's hash changes.
- **No alternative descriptor set in version 3** (PI: "Drop the variant in v3"). The configuration lists none. `validate.sensitivity.variants()` runs `alt_descriptors` only where a configuration lists a set. Every other variant keeps its index in `VARIANTS`, so its seeds do not move.
- **Arm B's rule for p0: minimax over the true number of active descriptors** (PI: the recommended option). It is pre-registered here, before Arm B is built or run.
  - **Where.** At the Shields-like cell: 12 kraken ligands, n = 50, both noise levels, true k = 1, 2, 4 and 8 active ligand descriptors among the 20, ten seeds each. The model is fitted with p0 = 1, 2 and 4.
  - **Criterion.** New-ligand prediction. For each p0, take the mean over seeds and noise levels for each k, then the worst of those over k. Choose the p0 with the best worst case. Ties within one standard error go to sign recall, then to the smaller p0.
  - **Then** the full grid (L × k × n × noise) runs once with the chosen p0 and gives the recommendation table (`reports/phase1_version3_proposal.md`, data-requirements study).
- **Gate screening on the selected descriptors** (PI: "why not do the gate screening on all selected descriptors"). It adds no fits. Selection already fits the base model on the calibration rows, and in every training fold, before any candidate. So the screen can run after those fits, on what each fit selects:
  - the nominations use the full calibration fit;
  - the re-screen in each fold uses that fold's own base fit, so no held-out row reaches it.
  
  The horseshoe shrinks slopes rather than switching them off, so "selected" needs a rule. **Pre-registered here (Claude Code's proposal; the PI may amend it before version 3 is pre-registered):** a candidate counts as selected when the 80% central posterior interval of its turnover slope excludes zero. If more than four qualify, the four with the largest absolute posterior median are kept; if none qualify, no gate is screened. Four screened descriptors keep the permutation test's power near version 2's: for a perfect cliff on 7 of 12 ligands the minimum p is about 0.01. The configuration says `threshold: {on: selected}`.
  - **Built** (`calibrate/select.py`):
    - `selected_descriptors` applies the rule.
    - With `on: selected`, `select` screens after the base fit, and the base model's k-fold fits record each training fold's selection for the re-screens.
    - A subsample's record carries `selected`, which Arm A needs.
    - Tested with stubbed fits: the record, k-fold scoring, the gate re-screened in all ten folds, and no screen when nothing is selected.
  - The gate-recovery study (D-053) still measures the screen over every screenable descriptor. It was written for version 2 and is not rerun here.

*PI decisions; Claude Code (rules as written, prior predictive run).*

## D-079 (27 Nov 2026). Arm B of the data-requirements study: design, pre-registered before it runs

- **Purpose** (D-075; proposal, data-requirements study): how many experiments n and distinct ligands L a version 3 world needs to recover its active ligand descriptors, get their signs, predict and extrapolate to new ligands; and, first, the horseshoe's p0 by D-078's rule. Simulated worlds only: no real outcome is read, so Arm B may shape version 3's choices (D-075).
- **Worlds** (`audit/data_requirements.py`). One world per cell and seed index, the same for every p0, so the p0 values are compared on the same worlds and the same calibration rows:
  - L + 6 kraken phosphines drawn without replacement, never one of the 12 Shields ligands; the 6 are held out;
  - version 3 prior parameters over them;
  - the ligand slopes replaced by a planted truth:
    - k of the 20 candidates active, each with a turnover slope of random sign and size 0.25 + |Normal(0, 0.5)| per IQR;
    - the side slope equal to that plus Normal(0, 0.375) (D-034);
    - no deactivation slope;
    - every other ligand slope exactly zero;
  - bounded noise with σ_tot = 4% ("low", the prior's median) or 8% ("high"), w = 1/7.
- **Fits.** n random designs from the L ligands' grid, measured once (failed runs dropped, below the detection limit read as 0). They are fitted by the version 3 model with the base structure (structure selection is not studied) and the horseshoe at p0, through the DataGuard, with the default sampler settings and acceptance rule. Only accepted fits are summarised, and acceptance is reported.
- **Measures:**
  - recovery: precision and recall of the selected descriptors (D-078's rule) against the active ones;
  - sign recall: active descriptors selected with the true sign;
  - recovered against true mechanistic share;
  - M1: Spearman ρ on the L ligands' designs outside the calibration rows;
  - new-ligand ρ: on the 6 held-out ligands' grid, their corrections drawn as in P1.9 (`extend_new_levels`).
- **Stages.**
  - `p0`: L = 12, n = 50, both noise levels, k = 1, 2, 4, 8, p0 = 1, 2, 4, ten seeds: 240 fits.
  - `choose`: D-078's rule. For each p0 and k, the mean new-ligand ρ over seeds and noise levels; the worst over k; the best worst case wins. p0 values within one standard error of the best one's worst case tie. Ties go to the mean sign recall, then to the smaller p0. A k with no accepted fit counts as the worst possible case.
  - `grid`: L = 6, 12, 24, 48; k = 1, 2, 4, 8; n = 25, 100, 400; both noise levels; ten seeds; the chosen p0: 960 fits.
  
  This is the proposal's reduced design: L and k fully crossed, n at three levels. The recommendation table marks cells with mean M1 ≥ 0.6 and sign recall ≥ 0.8 (the plan's M1 level and D-061's sign recall). New-ligand ρ is reported with no pass level.
- **Smoke run** (one p0-stage fit, not saved): 188 s on one process. The fit had one divergence, so it was not accepted. The planted slope (−0.62 on `nbo_lp_P_e_boltz`) was not selected at n = 50 with p0 = 1. True share 0.89 against 0.83 recovered; M1 0.76; new-ligand ρ 0.67.
- **Then.** After `choose`, p0 goes into the priors file. The prior predictive check is rerun, and version 3 is pre-registered in the validation log (configuration hash, priors SHA-256, catalogue v1, commit, seeds) before SBC.

*Claude Code (design, on D-075 and D-078).*

## D-080 (28 Nov 2026). Arm B's p0 stage, first round; PI decisions: one refit for near misses, and component count in Arm B

- **First round of the p0 stage** (240 fits at 12 ligands and 50 experiments; `reports/phase1_data_requirements_arm_b.md`; records kept in `data/processed/data_requirements/p0_first_round/`).
  - **Choice.** D-078's rule chose p0 = 1. The three values tie within one standard error (worst cases 0.64, 0.60, 0.65), and sign recall broke the tie (0.06, 0.04, 0.03).
  - **Prediction.** Accepted fits predicted well: mean M1 0.82; new-ligand ρ 0.71.
  - **Recovery.** Accepted fits did not recover the descriptors. In 120 of 131 the horseshoe selected nothing; the other 11 selected one descriptor each, always a truly active one. Recall was 0.04 and precision 1.0. The recovered mechanistic share (0.66) was close to the true one (0.73), so the descriptors carry the effect collectively, but no slope is resolved at the 80% level.
  - **Acceptance.** 109 of 240 fits (45%) failed version 3's rule: 50 had divergences, 59 had R-hat above 1.01. Acceptance fell with k (68% at k = 1, 40% at k = 8) and at low noise. Most failures were narrow: 66 had R-hat between 1.01 and 1.02, and only 3 exceeded 1.05. 29 had one or two divergences, and only 4 had more than ten.
  - **Diagnosis.** A refit of one rejected world (`p0_L12_k1_n50_high_p1_05`) put its worst R-hat on `sigma_tot`: 1.0128, with a bulk ESS of 482. The intercepts and one base slope came next (about 1.007, ESS 420–570). The horseshoe mixed well (`hs_tau_ligand` 1.005, ESS 1,650). The unrounded R-hat of D-075 turns this shortage of effective draws into a rejection.
- **PI decision 1: one refit for near misses.** A version 3 fit is a near miss when it is rejected with R-hat at most 1.05 and at most two divergences. It is refitted once with twice the tuning and kept draws (2,000 and 2,000 by default), and judged by the unchanged rule (`calibrate/fit.py`, `Diagnostics.near_miss`).
  - Fold fits keep their own refit (D-044).
  - This replaces version 3's ESS-only retry, which it contains.
  - It applies to the SBC, the validation and Arm B. Version 2 is unchanged.
  - Arm B's 87 near misses are rerun under it, and p0 is chosen again by the same rule. The 22 far misses keep their records, since the new code reproduces them exactly.
- **PI decision 2: component count in Arm B.** So that the recommendation can say how many points a world needs for a given number of components:
  - worlds with the ligand alone (12 ligands × 9 conditions = 108 designs);
  - worlds with the ligand and the base (432 designs).

  Every n of 25, 50, 100, 200 and 400 up to half the world's grid is used, the validation plan's cap (D-056). With k = 1, 2, 4, 8, both noise levels and ten seeds, that is 480 fits at the chosen p0. A dropped factor takes its references with it: matching pairs, residual levels and pairs, the base's off-cycle reservoir, literature signs. The three-component worlds are the p0 stage's and the grid's L = 12 row. The stage is `components` (`audit/data_requirements.py`).

*PI decisions; Claude Code (first round, diagnosis, implementation).*

## D-081 (28 Nov 2026). Arm B: ARD against the horseshoe, on the same worlds (PI); pre-registered

- **PI decision.** Test automatic relevance determination (ARD) inside Arm B, on the same worlds and calibration points as the horseshoe ("for the big test"). Version 3 is not pre-registered until the comparison has reported.
- **Why** (Claude Code's assessment, given to the PI):
  - ARD copes with many descriptors and with curved effects, and fits in seconds.
  - At small n, marginal-likelihood lengthscales tend to declare descriptors relevant by chance, and a lengthscale measures curvature as much as importance. A strong linear effect can get a long lengthscale; this is reported in the GP variable-selection literature, cited from memory: Piironen and Vehtari 2016; Paananen et al., AISTATS 2019.
  - ARD gives no sign, so it could choose which descriptors enter the kinetic slopes but not replace them.
  - Across the 12 Shields ligands the 20 descriptors have rank 11. Five principal directions carry 90% of their variance, nine pairs correlate above 0.8, and the median descriptor's strongest partner reaches |r| = 0.80. So at 12 ligands no method can separate correlated descriptors; only more distinct ligands can, which is why Arm B varies L.
- **Design** (`audit/ard_comparison.py`).
  - **Worlds.** Every Arm B world once (80 p0-stage, 960 grid, 480 component; a world does not depend on p0), rebuilt with the same seed, so ARD sees the same rows and readings.
  - **Model.** BoTorch's standard SingleTaskGP: one lengthscale per input with dimension-scaled priors, inputs scaled to [0, 1] over the world's pool, outcome standardised. It is GP-EI's model (D-073), fitted to the calibration readings over every descriptor plus ln concentration and temperature.
  - **Selection, mirroring D-078.** A ligand descriptor's effect is the average change in predicted yield when it moves by 5% of its range, over 100 of the fitted ligands' designs; its posterior mean and sd are exact, as a linear functional of the GP. The descriptor is selected when the 80% interval excludes zero, at most four by |mean|. Its sign is the mean's sign.
  - **Measures.** Precision, recall, sign recall; AUC of the active against the inactive descriptors, by |effect| / sd and by inverse lengthscale; M1 and new-ligand ρ from the posterior mean.
  - **Horseshoe AUC.** The horseshoe's records for the grid and component stages will also carry each ligand slope's posterior median and 80% interval, for its AUC (by |median| / interval width). The p0 stage's records predate this and are compared on the thresholded measures only.
  - **Smoke run** (one world, not saved): 14 s. The planted descriptor (slope −0.62) was not selected (effect −0.04 ± 0.18), but the lengthscales ranked it high (AUC 0.89). M1 0.60 and new-ligand ρ 0.60, against the horseshoe's 0.76 and 0.67 on the same world.
- **Proposed reading, for the PI to confirm before any result is read.** Over the three-component worlds at 12 ligands (the p0 stage at n = 50 and the grid's n = 25, 100 and 400), ARD replaces the horseshoe's selection in version 3 only if all three hold:
  - its mean sign recall is higher by at least 0.1;
  - its mean precision is at least 0.8;
  - its mean new-ligand ρ is lower by no more than 0.05.
  
  Otherwise the horseshoe stays. The other cells inform the recommendation table either way.

*PI decision; Claude Code (assessment, design, proposed reading).*

## D-082 (28 Nov 2026). Arm B: ARD's results on all 1,520 worlds; interim, because the horseshoe's grid and component stages have not run

- **Run.** `uv run python -m gymlab.audit.ard_comparison run --workers 6` at commit 6409570: 1,520 fits, no failed hyperparameter fit, 10–20 s each. Report: `reports/phase1_data_requirements_ard.md`. It is interim: the horseshoe columns hold only the p0 stage, at the first round's p0 = 1, while the near-miss rerun (D-080) is still rewriting those records.
- **Deviation from D-081.** D-081 asked the PI to confirm the reading before any result was read. ARD's results were read before that confirmation. The reading's text was committed (6409570) before the run started and is unchanged. Claude Code proposes applying it as committed. Any amendment the PI makes now comes after ARD's results, though not the horseshoe's grid, and is to be recorded as such.
- **At the reading's cells** (12 ligands, three components), ARD's mean precision is 0.14, 0.38, 0.52 and 0.59 (p0 stage, k = 1, 2, 4, 8) and 0.33, 0.35 and 0.37 (grid, n = 25, 100, 400).
  - Criterion 2 (precision ≥ 0.8) fails at every cell. All three criteria must hold, so under the reading as committed the horseshoe stays, whatever its grid numbers.
  - Criteria 1 and 3 will be reported once the horseshoe's grid has run. Against the horseshoe's interim p0-stage records, ARD's sign recall is higher by 0.06–0.14 and its new-ligand ρ lower by 0.09–0.13.
- **Diagnosis** (exploratory, not pre-registered). The rate at which a descriptor's 80% interval excludes zero, before the cap of four:

  | worlds | inactive descriptors | active descriptors |
  | --- | --- | --- |
  | L = 6, n = 25 / 100 / 400 | 0.002 / 0.029 / 0.049 | 0.007 / 0.070 / 0.100 |
  | L = 12, n = 25 / 50 / 100 / 400 | 0.019 / 0.038 / 0.059 / 0.116 | 0.040 / 0.120 / 0.157 / 0.273 |
  | L = 24, n = 25 / 100 / 400 | 0.029 / 0.101 / 0.180 | 0.080 / 0.283 / 0.420 |
  | L = 48, n = 25 / 100 / 400 | 0.044 / 0.102 / 0.200 | 0.103 / 0.350 / 0.547 |

  - The rule is not too liberal for ARD: an inactive descriptor is flagged no more often than the nominal 20%. The weakness is discrimination: an active descriptor is flagged only two to four times as often as an inactive one. With 20 candidates and k active, a ratio of three gives an expected precision of 3k / (3k + 20 − k): 0.14 for one active descriptor, 0.43 for four and 0.67 for eight. The observed values are 0.14–0.59.
  - The rankings agree. ARD's AUC by effect is 0.53–0.74 and by lengthscale 0.52–0.76; at 12 ligands, 0.55–0.69 and 0.52–0.74.
  - Neither method identifies the active descriptors at 12 ligands. The horseshoe selects almost nothing (recall 0.00–0.07, precision 1.0 when it selects); ARD selects something but mostly the wrong descriptors (recall 0.04–0.35).
  - ARD's recovery grows with both ligands and points:
    - recall at n = 400 is 0.14, 0.35, 0.37 and 0.44 for L = 6, 12, 24 and 48;
    - at L = 12, it is 0.04, 0.20 and 0.35 for n = 25, 100 and 400.
  - The worlds are drawn from version 3's own model family, so the horseshoe's M1 and new-ligand ρ have a home advantage that ARD lacks. The recommendation table is to say so.
- **Next.** Run the horseshoe's grid and component stages with the slope summaries (D-081), then regenerate the report and apply the reading.

*Claude Code (run, diagnosis); the reading awaits the PI.*

## D-083 (28 Nov 2026). Arm B's p0 stage, second round: p0 = 1 again; slope summaries added for the grid and component stages

- **Rerun** (D-080): the 87 near misses refitted once at double length, at commit b5854cb's code (`run --stage p0 --workers 14`, no errors). 39 of them are now accepted and 48 are not.
- **Acceptance** rose from 131 to 170 of 240 fits (from 55% to 71%): from 39 to 54 at p0 = 1, from 47 to 59 at p0 = 2, and from 45 to 57 at p0 = 4.
  - Of the 70 still rejected, 45 have R-hat within 1.01 but divergences (21 with one or two, 24 with more). 22 have R-hat between 1.01 and 1.05, and 3 above 1.05.
  - The sampler already runs at target_accept 0.99, so the divergences come from the posterior's geometry, not from too large a step. The SBC and the version 3 validation fits may be rejected at a similar rate. Nothing is changed here; the acceptance rule stands.
- **p0 by D-078's rule**:
  - the worst case over k is at k = 8 for all three values: 0.66 ± 0.05 (p0 = 1), 0.65 ± 0.06 (p0 = 2) and 0.65 ± 0.06 (p0 = 4);
  - all three lie within one standard error of the best;
  - the tie goes to sign recall: 0.04, 0.03 and 0.04, where p0 = 1's 0.042 is narrowly above p0 = 4's 0.035.
  
  **p0 = 1**, as in the first round. The choice is a tie decided by a near-zero measure: at 12 ligands and 50 points, p0 makes no detectable difference.
- **Recovery is unchanged by the rerun.** 12 of the 170 accepted fits select anything (11 of 131 before). Each picks exactly one descriptor, and it is always an active one. Mean recall and sign recall are both 0.04.
- **Records.** The grid and component stages' records also carry each ligand slope's 80% interval and median (`select.slope_summary`, which `selected_descriptors` now reads, unchanged in behaviour), and the AUC by |median| / interval width (`data_requirements.slope_scores`). The AUC helper moved from `ard_comparison` to `data_requirements.auc`, so both methods are ranked by one function. The p0 stage's records are not refitted for this.
- **Next.** The grid stage (960 fits) and the component stage (480 fits) at p0 = 1. Writing p0 = 1 into the priors file and rerunning the prior predictive check come after those stages: Arm B builds every world from that file, so it stays unchanged until Arm B ends. The PI's decision on D-081 comes first in any case.

*Claude Code (rerun, choice by the pre-registered rule, implementation).*

## D-084 (28 Nov 2026). PI decision: 50 points is no longer the working calibration size; the size comes from Arm B

- **PI decision** (comment on the build guide, 28 Nov): "we also need to move on from this 50 datapoint original idea (update your project documentation please) it is clear that 50 points are not enough, so lets see the results of run of Arm B to have a better idea of how many points are needed."
- **What changes.** The plan makes the calibration size `n_cal` a setting, with "about 50" as the working figure (EXECUTION_PLAN.md, Section 1, "Calibration size"). That working figure is withdrawn. The evidence so far:
  - At 12 ligands and 50 points, 12 of 170 accepted Arm B fits select any descriptor (D-083), and ARD does no better (D-082).
  - Version 2's validation at 50 points passed M1–M8, but no subsample kept a gate (D-061).
  
  Version 1's and version 2's results at 50 points stand as reported.
- **How the new size is chosen: from Arm B only**, the simulated worlds with no real outcome, before version 3 is pre-registered.
  - D-079 already pre-registered the table: cells with mean M1 ≥ 0.6 and sign recall ≥ 0.8.
  - **Claude Code's proposal for picking one size from it,** for the PI to confirm before the grid's results are read: for Shields (L = 12, three components), the smallest grid n at which every k meets both levels.
  - If no n does, the table says that at 12 ligands more points cannot recover the descriptors, because of the ligands' rank (D-081). The PI then decides between the largest size and a change of model or data set.
- **Not from Arm A.** Arm A is part of version 3's validation and reads validation scores, so choosing the pass-level size from it would tune the protocol on validation data. Arm A still reports the full learning curve, to 800 points.
- **What follows from it:**
  - the SBC runs at the chosen size, since it checks the fitting at the size it will be used;
  - validation's pass levels (M1–M8) are read at that size;
  - the plan's per-size subsample counts are set for it when version 3 is pre-registered.
- **Not changed yet.** No code or configuration changes: `subsample.PLAN`, `LEARNING_CURVE_V3` and the SBC's default size stay as they are until the size is chosen. Arm B is running, and every fit reloads the code.

*PI decision; Claude Code (consequences, proposed reading).*

## D-085 (28 Nov 2026). PI decisions: Arm B's grid drops n = 25 for n = 800; a p0 = 5 sensitivity arm; both pre-registered before any grid cell is read

- **n = 800 replaces n = 25 in the grid** (PI: "why 25 if 50 is not enough 25 will never be lol we should replace 25 by 800, keep the 25 that have already run").
  - The grid's sizes are now n = 100, 400 and 800 (`GRID`). A cell runs only if n is at most half its world's grid (L × 144 designs), as in the component stage (D-080). So n = 800 runs at L = 12, 24 and 48, but not at L = 6 (864 designs). That gives 880 grid fits.
  - **Kept:** the 20 n = 25 fits already finished (L = 6, k = 1, both noise levels), on disk and reported in their own rows marked "retired" (`GRID_RETIRED_N`). No new n = 25 fit runs. ARD's fits on all 320 n = 25 worlds stay in its comparison, and ARD also runs on the 240 new n = 800 worlds.
  - **Cost:** the run was stopped at 41 grid fits (n = 25: 20, n = 100: 20, n = 400: 1) and restarted from the new list. Fits at n = 800 take longer, so the estimate rises above the earlier 15 hours.
- **A p0 = 5 sensitivity arm** (PI: "yes add it at p0 = 5"; `audit/p0_sensitivity.py`).
  - **Why.** The p0 stage chose p0 = 1 at L = 12 and n = 50, where the fits select almost nothing whatever p0 is (D-083), so the tie there says little. p0 sets the horseshoe's global scale τ0 = p0 / (20 − p0) / √L: 0.015 at p0 = 1 and 0.096 at p0 = 5, for L = 12.
  - **Design.** The grid's worlds at n = 400 with k = 4 and 8, every L and both noise levels, ten seeds: 160 fits at p0 = 5. A world's seed depends only on its cell and seed index, so each fit sees exactly the rows and readings of its p0 = 1 twin in the grid, and the comparison is paired.
  - **Reading (pre-registered here, before any grid cell is read).** Over the pairs in which both fits are accepted, pooled over these cells:
    - if p0 = 5's mean sign recall exceeds p0 = 1's by at least 0.1 (D-081's margin), the grid's recommendation is marked sensitive to p0 at these cells;
    - the PI then decides between keeping p0 = 1 and adopting p0 = 5 for version 3, which would rerun the prior predictive check;
    - otherwise p0 = 1 stands.
    
    Every measure is reported per cell either way.
- **Queue:** grid, then components, then the p0 = 5 arm, then ARD on the new worlds, all resumable.

*PI decisions; Claude Code (design, reading, implementation).*

## D-086 (28 Nov 2026). PI decision: new ligands only from a strict two-gate domain around the Shields ligands

- **PI decision** ("do this", on a recommendation the PI pasted): restrict new kraken ligands to a strict domain, so that worlds do not become "full divination". The domain is set in descriptor space, not by Morgan Tanimoto.
  - **Why not Tanimoto** (Claude Code's assessment). The model sees a ligand only through its 20 descriptors. Structure and descriptor distance agree only in part (Spearman −0.48 over kraken):
    - 383 ligands are close in descriptors but structurally unlike any Shields ligand (Tanimoto < 0.3);
    - 44 look similar (Tanimoto ≥ 0.4) but lie far in descriptors;
    - the Shields ligands' own nearest-neighbour Tanimoto has median 0.50 and minimum 0.21, so a structural rule would call half of them out of domain.
    
    Tanimoto remains the right tool for the substrate dial (D-072), where the aim is recognisability and the effects are invented.
- **The rule** (`worlds/ligands.domain`, version 3). The limits come from the 12 Shields ligands alone, by leave-one-out.
  - **Gate 1:** no descriptor outside the Shields ligands' range (the box of D-077).
  - **Gate 2a:** the distance to the nearest Shields ligand in standardised descriptors is at most their typical leave-one-out spacing (median 2.25).
  - **Gate 2b:** the distance off the plane of their 5 leading components (90% of their variance) is at most their typical leave-one-out value (median 2.3). The pasted recommendation names this check. At the widest leave-one-out value (12.5) it would bind almost nothing (1,165 of 1,544 pass), so it uses the median, like gate 2a.
  - **Excluded:** the extended test set's two ligands (kraken:162 and kraken:5) are never inside, so no world offers them.
- **Counts** (1,544 kraken phosphines, neither Shields nor test ligands; no yield read):

  | rule | ligands |
  | --- | --- |
  | gate 1 alone | 120 |
  | gate 2a alone | 275 |
  | gates 1 + 2a | 84 |
  | **gates 1 + 2a + 2b (adopted)** | **80** |
  | gates 1 + 2a with a 5% box margin | 122 |

  80 ligands give C(80, 12) ≈ 6 × 10¹³ possible 12-ligand sets. The adopted rule is the strict one; the 5% margin was allowed by the recommendation but not taken. The survivors' distances run from 0.64 to 2.24, and the explorer's data carry each ligand's distance for ranking.
- **Anchor** (descriptors only; the extended set's yields stay unread, and no limit was set from them):
  - P(Ph)₂Cy lies inside the box, at distance 2.09, off-plane 1.0;
  - Cy-JohnPhos has 1 descriptor outside the box, at distance 2.31, off-plane 2.0.
  
  So P1.9's two real test ligands sit at the domain's edge, one just inside and one just outside. The final test measures exactly this boundary.
- **Applied to:** the explorer (map colouring, the inside/outside tag, the "12 new, inside" random set) and every version 3 world that swaps in kraken ligands. Version 2's two-descriptor hull is unchanged.
- **Not applied to Arm B yet.** Its held-out ligands are random kraken ligands. The same rule relative to each world's own L fitted ligands leaves too few candidates at L = 6: median 14 per world over 20 random sets, and 0 in some. At L = 12 the median is 189. How Arm B's held-out ligands follow the rule is for the PI. Arm B does not read `inside`, so the running fits are unchanged.

*PI decision; Claude Code (assessment, counts, implementation).*

## D-087 (28 Nov 2026). PI decision: Arm B ranks the held-out ligands themselves, over 12 of them; RDKit loads again

- **Why.** Arm B's `new_ligand_rho` ranks every design of the held-out ligands together, with base, solvent, concentration and temperature varying. The model knows those factors from the fitted ligands, so the measure can be high even when the held-out ligands themselves are ranked poorly. Claude Code found this on 28 Nov; the PI agreed ("if good implement").
- **Measures** (`data_requirements.ligand_scores`, recorded for the horseshoe and for ARD):
  - `ligand_rho`: Spearman ρ between each held-out ligand's predicted and measured mean yield over its designs, with failed runs left out of the measured mean;
  - `best_ligand_hit`: whether the predicted best ligand is the measured best (chance 1 in 12);
  - `best_ligand_rank`: the measured rank of the predicted best.
  
  `new_ligand_rho` is still recorded. The new measures are reported beside the pre-registered table (D-079, D-084), not in its reading.
- **12 held-out ligands per world** (`H_NEW`, 6 before), because ranking 6 is coarse. A world draws its ligands and its parameters for L + 12 ligands, so every world changes.
  - **Redone:** the 41 grid fits on the current list, and ARD's grid and component fits. Their records with 6 held-out ligands are kept in `data/processed/data_requirements/archive_h6/`.
  - **Kept as they are:** the p0 stage (240 fits, done; its choice stands), the 20 retired n = 25 grid fits, and ARD's twins of both, all with 6 held-out ligands and without the new measures. Each comparison still pairs the same worlds.
- **Held-out ligands are still random kraken ligands.** Whether they should follow the two-gate domain around each world's fitted ligands (D-086) is still for the PI. At L = 6 the rule leaves too few candidates.
- **RDKit.** The RDKit tests pass again (21 in `test_environment`, `test_catalogue` and `test_mlip_descriptors`). RDKit 2025.3.3, the version the PI found to load under Windows Smart App Control, has been pinned in `pyproject.toml` since 26 Nov and is the one installed. So no dependency changes; the block seen this morning has cleared.
- **An incident, recorded.** Running the formatter after a failed edit command left its file list empty, so `ruff format` rewrote 25 files in the untracked `.agents/` folder: 13 Python scripts and the Python code blocks of 12 Markdown files. The change is formatting only. Git cannot restore it; reinstalling that folder's source does. No tracked file was changed by it. Formatter commands now run only after a successful edit, on a named, non-empty list.

*PI decision; Claude Code (diagnosis, implementation, incident).*

## D-088 (28 Nov 2026). The substrate dial revised: Hammett electronics, MLIP sterics at a virtual Pd, signs from chemistry, 60 analogues per role

- **Origin.** A review by Gemini, which the PI passed on: "fix the problems, we could use our MLIP and conformer search mechanism ... we do not need to create a crazy number of new substrate just 40-80 for each". Claude Code checked each point against the code and the library before changing anything.
- **What was wrong (all confirmed):**
  1. **The steric count skipped substituents that are rings.** The old count left out any atom in a ring (`substrates.py`, line 234), so an ortho cyclopropyl scored 0. In the library, the ortho-cyclopropyl analogue had bulk 1, from its fluorine alone, while 2,6-difluoro had 2.
  2. **The electronic descriptor carried no signal.** The Gasteiger charge at the C–Br carbon was 0.0535, 0.0533, 0.0533 and 0.0533 for para-OMe, para-CF₃, para-CN and para-Et. Their Hammett σp runs from −0.27 to +0.66.
  3. **The slopes had random signs** (Normal(0, σ)), so even at alignment 0 chemical intuition was wrong half the time.
  4. **Groups that change the mechanism were allowed:** SMe (a Pd poison) was in the substituent list; a carbonyl next to the C–Br (chelation, direction) was not forbidden; nor was C–Cl on the heteroarene (a second oxidative-addition site at 120 °C).
  5. **Morgan Tanimoto ties across positions:** a methyl at any of the four free positions scores 0.417. This is real, but the Tanimoto measures recognisability, which is the dial's purpose (R4), so it is kept. Position now enters the chemistry through the two descriptors below.
- **Fixes** (`worlds/substrates.py`, `configs/chemistry/substrates/shields_direct_arylation.yaml`):
  - **Electronic:** the sum of Hammett constants of the reacting ring's substituents, by position: σm at meta, σp at para and at ortho, since the ortho steric part is the other descriptor. The values (13 substituents) are transcribed from Hansch, Leo and Taft, *Chem. Rev.* 1991, 91, 165, Table I. **Checked the same day against the paper, which the PI added** (`external/hammet/hammet.pdf`, SHA-256 in `docs/data_cards/sources.md`): all 13 values match Table I (journal pp. 168–172). The entry number and page of each are in the spec. The MLIP's charges are not used: they did not transfer for phosphorus (R² 0.10, D-028).
  - **Steric:** percent buried volume (morfeus, 3.5 Å sphere, H excluded) at a virtual Pd placed 2.0 Å from the reacting carbon, along C–Br for the aryl bromide or C5–H for the imidazole, with the leaving atom excluded. It is Boltzmann-averaged over the MLIP conformer ensemble (`descriptors.conformer`, MACE-POLAR-1-L, the kraken-style pipeline of D-028). The 2.0 Å is a typical Pd–C(aryl) bond, not cited from `external/papers/`. Rings, conformations and crowding on both sides now count. The cheap atom count used to choose the library now includes ring substituents.
  - **Signs from chemistry** (spec `effects` and `coupling`; Claude Code's reasons, uncited, for the PI to review). Slopes are in ln k per library IQR:

    | slope | prior | reason |
    | --- | --- | --- |
    | aryl bromide σ | +0.5 ± 0.35 | electron-poor aryl bromides add to Pd(0) faster; attenuated, since C–H activation often limits turnover |
    | imidazole σ | +0.5 ± 0.35 | a more acidic C5–H favours concerted metalation–deprotonation |
    | aryl bromide %Vbur | −0.3 ± 0.35 | bulk next to C–Br hinders oxidative addition and later steps |
    | imidazole %Vbur | −0.3 ± 0.35 | bulk next to C5 hinders its approach to Pd |
    | coupling, aryl bromide %Vbur × ligand bulk | −0.3 ± 0.3 | bulky ligand and crowded aryl bromide clash |

    The spreads leave about 8%, 20% and 16% of worlds against intuition, so the dial still holds surprises. A spec without priors keeps D-072's sign-free draws.
  - **Filters:** SMe removed from the substituents; `[SX2]` forbidden on both roles; `Br-c:c-[CX3]=[OX1]` forbidden on the aryl bromide; `[#6]-[Cl,Br,I]` on the heteroarene.
  - **Size (PI: 40–80):** 60 per role plus the original. They are spread over the dial's similarity range (bins of 0.05 from 0.30 to 0.65, filled as evenly as their candidates allow), with the most varied in σ and atom count chosen within each bin (greedy maximin), deterministically. Only these 122 molecules get the MLIP, and the results are cached in `data/processed/substrates/`, so a build resumes.
- **The build:**
  - **Candidates after the filters:** 927 aryl bromides (1,272 before) and 255 imidazoles (328 before).
  - **MLIP time:** 16 minutes in all for 122 molecules (336 s and 637 s; the slowest 38 s), on the RTX 5090 while Arm B used 14 CPU workers.
  - **Ranges:**
    - aryl bromides: σ −0.27 to 1.09 (original 0.06), %Vbur 22.5 to 34.1 (original 24.4);
    - imidazoles: σ −0.44 to 1.07 (original 0.49), %Vbur 24.1 to 34.1 (original 26.0).
    
    σ and %Vbur are nearly independent (Spearman 0.06 and 0.15).
- **A limit, reported.** Close analogues are scarce: only 12 aryl bromide candidates and 6 imidazole candidates are more similar than 0.45, and none above 0.65 (a single edit to an 8-heavy-atom molecule changes its fingerprint a lot). So at dial settings up to about 0.25 the dial picks among 2–3 analogues per role, as before. Rescaling the dial to the library's similarity quantiles would spread those settings out; that is a dial design choice for the PI.
- **Worlds with the substrate dial above 0 change.** Dial 0 and every other dial are unchanged; Arm B does not use the substrate dial.

*PI request (via Gemini's review); Claude Code (verification, design, implementation, reasons).*

## D-089 (28 Nov 2026). PI decisions on the five open items

Given through the decision page (Gemini 4 Neon's explanations of D-078 to D-088, with Claude Code's notes). The PI's words are quoted where they add to the choice.

1. **The substrate sign priors (D-088): approved as written.** PI: "make it clear that for sheilds derived worlds these numbers are made up (i.e only 2 substrates are used so the numbers don't come from experimental data but hard coded arbitrary numbers)". Done in three places:
   - the substrate spec's header says so;
   - every world's substrate layer now carries a `basis` field next to `invented: true`: "invented: the Shields data hold one substrate pair, so no substrate effect comes from experimental data; the slopes are draws from hand-set priors";
   - the build guide says it too.
   
   The agent's card still shows only the substrates, never the effects. **The website** should say the same wherever it shows the substrate dial. Gemini is working on the site, so this is passed to the PI.
2. **Arm B's ligands: all from the Shields two-gate domain.** The PI ticked "domain rule from 12 ligands up; the 6 nearest at L = 6", and added: "any new ligands picked from kraken wheter 6 or 12 or 48 need to be in the applicability domain defined by the current two gate test". Claude Code reads the note as deciding the matter.
   - **The rule.** Every kraken ligand an Arm B world uses, its L fitted ligands and its 12 held-out ligands alike, comes from the 80 in-domain kraken ligands of D-086 (`data_requirements.context`).
   - **Why this needs no special case.** Arm B's worlds are not fitted to the Shields ligands: each is a simulated world on its own L kraken ligands. The fixed pool of 80 holds L + 12 even at L = 48 (60 of 80), so the L = 6 problem of the rule ticked disappears, and Arm B measures exactly the regime the benchmark worlds use.
   - **What it costs.** Ligands within one domain vary less than random kraken ligands, so descriptors will be harder to recover. That is the realistic case.
   - **Redone.** The 79 grid fits since the last restart were archived (`archive_random_pool/`), and the grid, component, p0 = 5 and ARD stages restarted on domain worlds.
   - **Kept.** The p0 stage, and its p0 = 1, came from random kraken ligands; it is not rerun. p0 made no detectable difference there (D-083), and the p0 = 5 check (D-085) now tests p0 on domain worlds. The 20 retired n = 25 fits and ARD's p0-stage and n = 25 twins are kept as they were, on random kraken ligands with 6 held out, and each comparison still pairs the same worlds.
3. **D-081's reading: confirmed as committed, applied at n = 50, 100 and 400.**
   - **The cells.** n = 25 was retired (D-085); n = 800 is reported but not part of the reading.
   - **The numbers it applies to.** The p0 stage's cell (n = 50) is read from that stage's records. The grid cells (n = 100 and 400) are read from the rerun on domain worlds.
   - **What it implies.** ARD's precision at every 12-ligand cell so far was 0.14–0.59 against the required 0.8, so the horseshoe stays unless the rerun reverses that. The decision is final once the rerun reports.
4. **The "selected" rule (D-078): confirmed** as written. A slope is selected when its 80% central interval excludes zero; at most four are kept, by absolute posterior median.
5. **The calibration size (D-084): confirmed, before any grid cell is read.** n_cal is the smallest grid n at L = 12 (three components) at which every k meets mean M1 ≥ 0.6 and mean sign recall ≥ 0.8. If no n does, the PI chooses between n = 800 and a change of model or data set.

*PI decisions; Claude Code (implementation of 1 and 2, record).*

## D-090 (28 Nov 2026). PI decision: the roughness floor. A dial means the same in every world; a calibrated world a dial pushes below the floor is rejected, never capped

- **PI decision.** PI: "it is dangerous do allow the dial to go all the way to 1 and cap it internally half way if the world is rejected as then for two worlds dial at 1 will have different meaning". This settles D-077's finding 3.
  - Claude Code had recommended capping the amplitude per world, by analogy with `keep_top`. It withdrew that: a per-world cap makes one dial setting mean different perturbations in different worlds, which confounds the dial study.
- **The rule** (`worlds/sampler.make_world`, `MECHANISTIC_FLOOR`, `WorldRejected`):
  1. **A dial adds the same perturbation in every world.** There is no per-world cap; for roughness, the amplitude at dial 1 is a_max in every world.
  2. **A calibrated world that a dial pushes below the floor is rejected.** That is a world built from a posterior draw (draw index ≥ 0), whose mechanistic share (`dials.descriptor_share`, the canonical definition of D-075 and D-076) is at least 0.5 before its dials and below 0.5 after. `make_world` raises `WorldRejected`, and the caller draws another world and logs the rejection (plan task P3.4).
  3. **Prior worlds are not checked.** Arm B, the explorer and the tests build them, so all of those are unchanged.
  4. **A calibrated world already below the floor at dial 0 is not this rule's matter.** It belongs to the core floor (D-075), enforced with version 3's calibrated worlds (P3.4).
- **To set in the dial study** (P3.5, the last step of version 3's test chain):
  - **The maximum amplitude.** a_max (1.5 now, D-067) is tuned on version 3's calibrated worlds so that rejections at dial 1 are rare. The proposed target is at most 5% of calibrated worlds, for the PI to confirm then.
  - **The rejection rate** at each dial setting is reported.
  - **Paired comparisons.** Strategies are compared on the worlds valid at every setting compared, so the hardest setting is not run on a self-selected subset.
- **Why the numbers wait.** The example that raised the issue was a prior world with synthetic descriptors: seed 6, whose share falls from 0.98 to 0.47 at roughness 1 on the canonical share. D-075's floor is for calibrated worlds, and version 3 has none until its validation and reference fit.
- **Tests.** D-077's strict expected failure (`test_roughness_keeps_a_world_that_meets_the_floor_above_it`) is replaced by `test_a_calibrated_world_pushed_below_the_floor_is_rejected_not_capped`. Prior parameters with draw index 0 stand in for a posterior draw: seed 6 is rejected at roughness 1, seed 3 is kept (0.98 to 0.85), and the same seed-6 world as a prior world is not checked.

*PI decision; Claude Code (rule as implemented, scope, tests).*

## D-091 (28 Nov 2026). PI decision: Arm B runs the design-settling cells first, within 12 hours

- **PI decision:** "prioritise the most important test for the design decision so we are finihed in the next 12 h max and can settle the final design". The full Arm B queue (grid at every L, the component stage, the p0 = 5 check at every L, ARD) was estimated at 30–45 hours. The measured fit times were 7.5 min at L = 6, n = 100 and 17.8 min at L = 6, n = 400, per worker, with 14 workers.
- **What settles version 3's design** is the Shields setting, 12 ligands and three components, so that runs now:
  - **the horseshoe grid at L = 12:** n = 100, 400 and 800, k = 1, 2, 4 and 8, both noise levels, ten seeds (240 fits). It feeds the calibration-size rule (D-084, D-089) and D-081's n = 100 and 400 cells;
  - **ARD on the same worlds,** in parallel on 4 spare cores, for D-081's reading;
  - **the p0 = 5 check at L = 12 only** (40 fits), for p0.
  
  Estimate: about 7–9 hours. New `--L` option on the three run commands (`data_requirements.only_L`).
- **A scope change to a pre-registered design, made before any of its results were read.** D-085's p0 = 5 check was pre-registered over every L at n = 400 with k = 4 and 8 (160 fits). It now runs at L = 12 only (40 fits), and its reading (pooled sign recall higher by at least 0.1) is applied to those 40 pairs. The other L cells may be run later and reported, but the reading for version 3 uses L = 12.
- **Deferred,** since nothing in version 3's design depends on it: the rest of the L = 6 cells (69 done, kept), L = 24 and 48, the component stage, and their ARD twins. They describe how much data other chemistries need, and can run later without changing version 3.

*PI decision; Claude Code (choice of cells, estimate, implementation).*

## D-092 (28 Nov 2026). D-081's verdict: the horseshoe stays in version 3

- **The reading** (D-081, confirmed in D-089 at n = 50, 100 and 400): ARD replaces the horseshoe's selection only if all three of its criteria hold.
- **Criterion 2 (ARD's mean precision ≥ 0.8) fails at every cell**, on ARD's results alone:
  - n = 50 (p0 stage): 0.14, 0.38, 0.52 and 0.59 for k = 1, 2, 4 and 8 (D-082);
  - n = 100 and 400, on the domain worlds of D-089 (12 held-out ligands, D-087): 0.29 and 0.33. n = 800, reported outside the reading: 0.29.
  
  **So the horseshoe stays,** whatever criteria 1 and 3 show. Those two will be reported when the horseshoe's 12-ligand grid finishes, together with the full comparison report.
- **ARD at L = 12 on domain worlds** (240 fits, run in parallel with the horseshoe grid; D-091), at n = 100 / 400 / 800:

  | measure | n = 100 | n = 400 | n = 800 |
  | --- | --- | --- | --- |
  | recall | 0.15 | 0.25 | 0.26 |
  | sign recall | 0.14 | 0.20 | 0.22 |
  | AUC by effect (chance 0.5) | 0.58 | 0.59 | 0.61 |
  | ligand ρ, held-out ligands by mean yield | 0.34 | 0.24 | 0.30 |
  | best held-out ligand found (chance 1/12) | 0.23 | 0.17 | 0.25 |
  | M1 | 0.80 | 0.91 | 0.89 |

  More points barely improve ARD's recovery at 12 ligands. That is what the rank-11 limit of 12 ligands predicts (D-081).

*Pre-registered reading applied; Claude Code (record).*

## D-093 (28 Nov 2026). New solvents and bases in a world, through the ligand swap's mechanism

- **PI request:** "for the new components we have added the ligands and the substrates but not the solvent (whihc should be easy via lapkin descriptors) and th base (maybe use something like pka), reuse when possible mechanisms already in place".
- **Assessment (Claude Code):**
  - **Solvents through Lapkin: yes.** Version 3 already describes solvents by Lapkin's dielectric constant and HBA (D-075), so a new solvent gets the fitted slopes and its own drawn correction, exactly as a kraken ligand does (D-070).
  - **Bases through pKa: not as a model descriptor.** The model describes bases by anion volume and cation radius. The Shields bases span pKa 4.76 to 5.03 only (acetate and pivalate), so no pKa effect can be fitted, and adding one would be another invented effect, like the substrates' (D-089).
  - **pKa is used instead as an eligibility test.** New bases come from the same family, alkali-metal alkanoates, whose basicity stays in the Shields range and whose volume tracks it, so the fitted descriptors still describe them.
- **Built** (`gymlab/worlds/components.py`; nothing in `ligands.py` changed). `component_world(config, encoder, params, factor, names, seed)` replaces a world's solvent or base levels. It reuses `ligands.swap_residuals`: kept levels keep their own and pair corrections, and new levels draw theirs at the world's scale, seeded by world and name. The off-cycle term acts through the base's descriptors, so new bases carry it.
- **Solvents:** Lapkin's 458, with eligibility judged against the four Shields solvents and by structure.
  - **The rules:**
    - aprotic: HBD at most butyronitrile's (0.287), and no O-H or N-H;
    - boiling point at least butyronitrile's (118 °C); melting point at most 25 °C;
    - elements C, H, N, O and F only: no second carbon-halogen bond (D-088's rule for the aryl bromide), no S or P;
    - nitrogen only in nitriles and amides (ureas and lactams included);
    - no non-aromatic C=C or C#C, aldehyde, anhydride, epoxide, or 1,3-dicarbonyl with an acidic C-H (acetylacetone binds Pd and takes the base).
  - **Structures:** SMILES from PubChem by CAS number, for the 126 solvents that pass the data filters. Only CAS numbers were sent. A SMILES is accepted only if its formula matches Lapkin's. Two CAS numbers that lost their leading zeros in the workbook gave no structure (an aniline and an alkene, excluded anyway). The table is git-ignored, with its SHA-256 in `docs/data_cards/lapkin.md`.
  - **Result:** 78 eligible new solvents, 36 inside the hull of the four Shields solvents in the model's standardised descriptors. They are ketones, esters, ethers, alkylbenzenes, alkanes, nitriles and amides (DMF, NMP, DMPU, tetramethylurea).
  - **A small inconsistency:** butyl acetate's dielectric constant is 5.07 in the catalogue the model was fitted with and 5.01 in Lapkin. Kept levels keep the model's values; new ones take Lapkin's.
- **Bases:** acetate, propanoate, isobutyrate and pivalate with Li, Na, K, Rb and Cs (20, the Shields four included), in the model's descriptors (computed anion volume, Shannon cation radius) with the catalogue's scaling. The Shields bases' values are identical to the model's.
  - **Inside the Shields hull (8):** the Rb salts of all four anions, and K and Cs with propanoate or isobutyrate.
  - **Outside (8):** every Li and Na salt, which the model extrapolates to.
  - **Excluded:** formate (a hydride donor), benzoate (aromatic, pKa 4.20), trifluoroacetate (pKa 0.23), carbonate, the phosphates and fluoride (other stoichiometry and speciation), and Mg, Ca and Ag. Each anion's pKa in water is recorded.
- **Not done here:**
  - **The website.** The explorer and episodes do not offer these swaps yet. Gemini is working on the site; the hand-off is `component_world` with names from `solvent_catalogue` or `base_catalogue`, as the ligand picker uses `ligand_world`.
  - **The site's data.** The solvent catalogue needs the Lapkin workbook and the SMILES table, neither committed, so on the site it needs the same one-off upload route as the kraken table (D-070).
- **Tests:** `tests/test_components.py` (4).

*PI request; Claude Code (assessment, design, implementation).*

## D-094 (28 Nov 2026). PI decision: few new solvents and bases, close to the domain and still varied

- **PI decision.** PI: "did you add safeguard like for the ligand and substrate to be sure that we stay close to in domain but still provide variations, for both the solvent and the bases we do not need too many new ones (anything between 4 and 10 new would be ok, pick the number that protect the best the stay close to in domain, quality over quantity, solvent and base don't need to boh have the same number of new candidates)".
  - Until now `component_world` accepted any eligible level, including ones outside the Shields hull, so the safeguard was weaker than the ligands' (D-086).
- **The safeguard.** A world may use only the Shields levels and a fixed pool of new ones (`ComponentCatalogue.pool`). `check_names` rejects anything else, naming the pool.
- **Solvents: 6.**
  - **Rule:** inside the hull of the four Shields solvents. Each candidate is assigned to its nearest Shields solvent, and each Shields solvent keeps its two closest, within the Shields solvents' typical (median leave-one-out) spacing, 1.58 (D-086's second gate).
  - **Why the typical spacing does not bind:** the four Shields solvents lie far apart, so all 36 inside pass it. The per-solvent pick is what keeps the pool close and varied.
  - **The pool:**
    - benzyl acetate (distance 0.02) and cyclohexyl acetate (0.03), near butyl acetate;
    - 1,3,5-trimethylbenzene (0.01) and 1,2,3,4-tetramethylbenzene (0.05), near p-xylene;
    - 2-methylbenzonitrile (0.31) and cyclohexanone (0.37), near butyronitrile.
  - **None near DMAc.** No eligible solvent inside the hull is nearest to it; its obvious analogues, DMF and NMP, lie just outside, and are not admitted.
- **Bases: 6.**
  - **Rule:** inside the hull and one substitution from a Shields base, the cation or the anion changed, not both.
  - **Why not a distance:** the Shields bases are a 2 × 2 grid whose spacings differ threefold (0.61 between K and Cs, 1.95 between acetate and pivalate), so one distance cannot judge both directions. The median-spacing gate would have kept only the two Rb salts, fewer than the four asked for.
  - **The pool:** RbOAc and RbOPiv (distance 0.29), and K and Cs with propanoate or isobutyrate (0.65–0.66). The two-substitution RbO2CEt and RbO2CiPr are left out.
- **Kept as before.** The eligibility rules (D-093) and the full catalogues stay, for the record.
- **Tests:** `tests/test_components.py` pins both pools, checks that both stay inside the hull, and checks that a level inside the hull but not in the pool is rejected (RbO2CEt, methoxybenzene), as is one outside it (LiOAc).

*PI decision; Claude Code (rules, numbers).*

## D-095 (29 Nov 2026). Arm B at 12 ligands: no calibration size passes D-089's rule, and more points cannot make one pass; p0 = 1 stands; the size is for the PI

- **What ran** (D-091), at commit 3989aea's code, with no errors:
  - the horseshoe's grid at L = 12 (240 fits);
  - the p0 = 5 check at L = 12 (40 fits);
  - ARD on the same worlds (240 fits, D-092);
  - a new oracle, `audit/arm_b_oracle.py` (240 worlds), described below.
  
  Reports: `reports/phase1_data_requirements_arm_b.md`, `_ard.md`, `_p0_sensitivity.md` and `_oracle.md`. Simulated worlds only: no real outcome was read.

### The calibration size (D-084, D-089 item 5): no n passes

The rule: the smallest n at L = 12 at which every k has mean M1 ≥ 0.6 and mean sign recall ≥ 0.8. Means over accepted fits, k = 1 / 2 / 4 / 8:

| n | accepted | M1 | sign recall | minutes per fit (median) |
| --- | --- | --- | --- | --- |
| 100 | 71/80 | 0.90 / 0.92 / 0.79 / 0.88 | 0.06 / 0.00 / 0.05 / 0.01 | 9 |
| 400 | 61/80 | 0.92 / 0.95 / 0.93 / 0.90 | 0.13 / 0.03 / 0.00 / 0.03 | 25 |
| 800 | 48/80 | 0.90 / 0.92 / 0.79 / 0.92 | 0.07 / 0.05 / 0.06 / 0.05 | 43 |

- **M1 passes at every n; sign recall fails at every n,** and does not rise with n. 6, 8 and 8 accepted fits select any ligand slope at n = 100, 400 and 800.
- **Acceptance falls as n grows,** from 89% to 60%.
- **So by D-089 the PI chooses** between n = 800 and a change of model or data set.

### Why more points cannot help: the oracle

- **The question.** Is the limit the number of points, or something more points cannot lift?
- **The oracle's test.** For each Arm B world, it takes the exact mean of ln k′_cat over each fitted ligand's designs, which is what a fit with infinitely many points would pin down. It regresses these means on the ligands' 20 descriptors with the same horseshoe (p0 = 1) and the same selection rule.
- **Two targets:**
  - the world's full per-ligand effect: slopes plus the Student-t, GP and averaged pair corrections, under a Student-t likelihood with the model's correction scale;
  - the planted slopes alone.
- **Two ligand pools:** the two-gate domain (Arm B's) and the whole kraken catalogue.

Mean sign recall over ten worlds, k = 1 / 2 / 4 / 8 (full target; the slopes alone reach 1.00 at every k ≤ 4 in every row):

| ligands | L = 12 | L = 24 | L = 48 |
| --- | --- | --- | --- |
| domain | 0.20 / 0.10 / 0.03 / 0.01 | 0.10 / 0.15 / 0.20 / 0.09 | 0.40 / 0.35 / 0.20 / 0.28 |
| catalogue | 0.20 / 0.10 / 0.12 / 0.05 | 0.60 / 0.40 / 0.53 / 0.31 | 0.90 / 0.65 / 0.65 / 0.46 |

1. **Not the number of points.** With infinitely many points, recovery at 12 ligands stays at 0.01–0.20, about where the grid's fits are.
2. **Not collinearity alone, at k ≤ 4.** The planted slopes alone are recovered perfectly at every L, even though the domain's descriptors are strongly correlated: the first principal direction holds 49% of their variance, and the median descriptor's strongest partner has |r| = 0.65.
3. **The per-ligand corrections.** Version 3's prior worlds give each ligand a correction (Student-t, scale HalfNormal(0.5), plus the GP) that is larger than the planted descriptor signal across 12 domain ligands. At k = 1 the slope part has sd 0.18 against 0.45 for the full per-ligand effect. With 12 ligands, the horseshoe cannot tell a slope from a correction.
4. **What would help.** More distinct, more varied ligands: on the whole catalogue at 48 ligands, recovery reaches 0.65–0.90 at k ≤ 4. The two-gate domain shrinks the descriptors' spread (median sd 0.36 against 0.88), so even 48 domain ligands reach only 0.20–0.40.
5. **Not a strict upper bound.** The oracle has no GP term and models one process only, so it cannot borrow strength from the side reaction; but it has no observation noise and no other nuisance parameter. Its fits on the full target did not diverge (no world above 1% of draws). The slopes-alone fits did diverge, because their noise scale collapses towards zero, but they still recover every planted slope.

### A contradiction in the rule at k = 8 (Claude Code's error)

- The selection rule keeps at most four descriptors (D-078, `calibrate/select.SELECTED_MAX`), so at k = 8 sign recall cannot exceed 0.5.
- D-084's proposal, which Claude Code wrote and the PI confirmed in D-089, required 0.8 at every k, k = 8 included. It could never have passed, whatever the data.
- Claude Code did not see this when it proposed the rule. Even without the cap, the oracle's slopes-alone target reaches only 0.06 at L = 12 and k = 8.

### Checks on the diagnosis (Gemini 4 Neon XHigh's review, read-only; Claude Code verified each point)

- **Crowding out.** The cap of four applies across all descriptors, ligand, base and solvent, before Arm B keeps the ligand ones (`select.selected_descriptors`), so base and solvent slopes could take the slots.
  - In the grid's records, every ligand slope whose 80% interval excludes zero was selected: 16 slopes in 14 of 153 accepted fits.
  - Sign recall without the cap is the same, 0.046. Not the cause.
- **Survivorship.** The rejected fits have lower sign recall (0.022 over 46) than the accepted ones (0.046), and similar planted slopes. Rejection does not hide successes.
- **The oracle's fairness.**
  - The first oracle used a correction scale twice the model's and a normal likelihood.
  - The committed one uses the model's scale and a Student-t likelihood, and gives the same sign recall in every cell.
- **Ranking.** The posterior does rank the active descriptors above chance: AUC by |median| / width 0.62, 0.66 and 0.71 at n = 100, 400 and 800. But their intervals do not exclude zero.

### p0: 1 stands (D-085's reading)

- **The reading.** Over 29 pairs in which both fits were accepted, sign recall is 0.02 at p0 = 1 and 0.03 at p0 = 5. The difference, 0.01, is below the 0.1 margin. Not sensitive.
- **Done.** p0 = 1 is written into `configs/priors/shields_direct_arylation.yaml` (it was the placeholder 2), and the prior predictive check rerun on 500 draws. **It passes** (`reports/phase1_prior_predictive_shields_direct_arylation.md`):
  - dead worlds 2.2%;
  - saturated worlds 0.0%;
  - the inactive share's 10th and 90th percentiles 2.6% and 75.6%.

### D-081: criteria 1 and 3, as D-092 promised

ARD against the horseshoe at the cells D-089 named (ARD − horseshoe):

| cell | sign recall (1: ≥ +0.1) | ARD precision (2: ≥ 0.8) | new-ligand ρ (3: ≥ −0.05) |
| --- | --- | --- | --- |
| n = 50, k = 1 / 2 / 4 / 8 | +0.08 / +0.13 / +0.14 / +0.06 | 0.14 / 0.38 / 0.52 / 0.59 | −0.13 / −0.09 / −0.13 / −0.12 |
| n = 100 | +0.11 | 0.29 | −0.10 |
| n = 400 | +0.15 | 0.33 | −0.13 |

Criterion 1 holds at the grid's cells, and at two of the four p0-stage cells. Criteria 2 and 3 fail everywhere. **The horseshoe stays** (D-092).

### What this means for version 3

- **The data cannot tell which ligand descriptor acts.** At the Shields scale (12 ligands), and under version 3's correction prior, no calibration size says which descriptor acts on turnover.
- **What a calibrated world's ligand slopes are.** They are the horseshoe's choice among the descriptors that reproduce the 12 ligands' effects, shared with the corrections.
- **What is still achieved:**
  - prediction on unseen designs (M1 0.79–0.95);
  - ranking of new ligands' designs (new-ligand ρ 0.70–0.80);
  - weakly, ranking of new ligands by mean yield (ligand ρ about 0.3; best ligand found 0.2 of the time, against 1/12 by chance).
- **The threshold screen.** It searches the descriptors the base fit selects (`on: selected`, D-078). With ligand slopes almost never selected, it will rarely propose a ligand gate. The literature gate on %Vbur(min) is unaffected.

### For the PI

Claude Code has not chosen. The options, with what each costs:

1. **n_cal = 800,** D-089's stated fallback.
   - Not post hoc.
   - Costs: 43 minutes per fit, against 25 at n = 400; acceptance of 60%. It gains no M1 over n = 400, and no sign recall.
   - The SBC (100 fits) and the validation would run at 800.
2. **n_cal from prediction alone,** stating openly that version 3 does not identify ligand descriptors at 12 ligands.
   - The smallest n at which every k has M1 ≥ 0.6 is 100; 400 is where M1 peaks.
   - This changes a pre-registered rule after its outcome was read, and is a post-hoc amendment to be labelled as such. The k = 8 contradiction above is a separate, honest reason to amend the rule.
3. **Change the model,** and rerun Arm B at L = 12 on fresh seeds. For example:
   - fewer ligand candidates, such as the domain's five principal directions, so the target is a chemical axis rather than one descriptor;
   - or a smaller correction scale relative to the slopes.
   
   The second must be justified without the real data: no landscape statistic on Shields before Phase 1 validation. Choosing it to make Arm B pass would tune the worlds to the test.
4. **Change the data set.** The Shields screen has 12 ligands, and the oracle says recovery needs about 24–48 varied ones. So this means another data set, not more Shields points.

*Claude Code (runs, oracle, diagnosis, record); Gemini 4 Neon XHigh (review). The choice of n_cal is the PI's.*
