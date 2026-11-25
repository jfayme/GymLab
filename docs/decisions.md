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
