# GymLab execution plan for Claude Code

Version 1.0, 25 November 2026. Owner: Jeff Ayme (PI). Executor: Claude Code, with a computational PDRA.

This file is the working specification for building and validating the first GymLab worlds. It supersedes the earlier implementation plan wherever the two differ. Section 2 lists what changed and why.

---

## 0. How to use this file

- Work through the phases in order (Section 14). Each task has an ID (for example `P1.4`), its inputs, outputs, tests and an acceptance criterion.
- **STOP** marks a review point. At each one, Claude Code stops, writes the named report to `reports/`, summarises it in the pull request, and waits for the PI's sign-off before starting the next phase.
- One pull request per task. Nothing merges without passing tests.
- When this file and the code disagree, the file wins until the PI changes the file. When the file is silent, choose the simplest option that keeps the rules in Section 13, and record the choice in `docs/decisions.md`.
- Units: SI plus chemistry conventions (mol L⁻¹ as M, °C in configuration files, K inside the engine, kJ mol⁻¹ for energies, yield in % (0–100) at the interface and as a fraction inside the engine).
- British English in all documentation and reports.

---

## 1. Decisions in force

| Topic | Decision | Source |
| --- | --- | --- |
| Purpose | Fully virtual training and test environment for agentic architectures; only the best architecture later goes to the laboratory | Earlier plan |
| First worlds | Homogeneous catalysis (validated on Shields et al., 1,728 reactions), then photocatalyst formulation (validated on the HypBO packaging of Burger et al., 1,109 formulations) | Earlier plan |
| World design | Chemistry-agnostic engine; each chemistry is a configuration file plus its data | Comment, 25 Nov |
| Model family | Kinetic catalytic-cycle models: selectable cycle templates plus switchable modules; LFER and Arrhenius rate constants | Comments, 25 Nov |
| Principle for surprises | Real grammar, invented sentences (Section 9.3) | Agreed 24 Nov |
| Catalysis observables | **Yield only**; the model keeps a side reaction internally but the card reports yield | Answer, 25 Nov |
| Descriptor choice | **A universal descriptor catalogue**, from which the chemist picks a few per world (Section 4) | Answer, 25 Nov |
| Calibration size | `n_cal` is a setting; about 50 is the working figure, to be matched to the small-data papers chosen later; validate at 25, 50 and 100 | Comment, 25 Nov |
| Validation emphasis | Trends (the grammar) must be right; exact yields (the sentence) need not be. Mean absolute error is reported, never a pass criterion | Answer, 25 Nov |
| Pass levels | As agreed, with three changes: MAE report-only; zero-yield AUC set at ≥ 0.70 (PI suggested 0.60, see R8, to confirm); factor rankings replaced by the trend test M7 | Answers, 25 Nov |
| Dials | Alignment, noise, roughness, hidden phenomenon: mappings agreed | Answers, 25 Nov |
| Complexity operators | All nine agreed, with the placements in the operator table (Section 9.2) | Answers, 25 Nov |
| Held-out seeds | Owned by the PI, kept outside the repository | Answer, 25 Nov |
| Viewers of held-out worlds | Closed until those worlds are scored (**default; not yet answered**) | To confirm |
| Kinetic discovery | A **mode of the catalysis world**, not a third world; scheduled for version 0.2 (**default; not yet answered**) | To confirm |
| Sign-offs | All five review points approved in principle; each still needs its report before the next phase starts | Answers, 25 Nov |

---

## 2. Scientific review of the earlier plan: findings and fixes

Each finding states the problem, why it matters, and what this plan does about it.

**R1. Validation data leaked into model design.** The earlier plan kept a module "if it improves held-out prediction on the real data". If "held-out" meant the validation set, the model's structure would be tuned on the data used to validate it, and the validation would overstate fidelity.
*Fix:* three tiers of data (Section 6.6). Structure and module choices use only the calibration subsample (cross-validation inside it). The validation set is touched once per frozen model version. The extended EDBO set (2 new ligands, 256 runs) is a final test used once at the end of Phase 1. A `DataGuard` raises an error if any fitting code sees a validation or test index.

**R2. Too many parameters for the data.** A full cycle with three to five processes, two to four descriptors per process, orders and activation energies has 30 or more parameters. Fifty endpoint yields cannot pin these down. In the Shields data, temperature and concentration each take only three levels (90, 105, 120 °C; 0.057, 0.1, 0.153 M), and reaction time and catalyst loading are fixed.
*Fix:* (a) calibrate the reduced form first (Section 5.4) and add modules only with evidence; (b) centre temperature and concentration so intercepts and slopes decorrelate; (c) use informative priors on orders and activation energies (Appendix A); (d) report posterior contraction per parameter, and treat parameters with little contraction as prior-driven, which then defines the spread of generated worlds; (e) switch off, in the Shields base world, every module that depends on catalyst loading or time, because the data contain no variation in either.

**R3. Which posterior generates the worlds was not stated.** Fifty-point fits demonstrate that the pipeline works from small data. They are not the best source of worlds for the Shields chemistry itself.
*Fix:* validation runs use `n_cal`-point fits. A separate reference fit on all 1,728 points provides the development world. Benchmark worlds come from new configurations, new kraken ligand sets and invented layers (Section 9), never from the reference fit with real names.

**R4. The Shields world is contaminated.** The dataset and its optimum are widely published, so an LLM agent may recall the answer.
*Fix:* the dial-0 Shields world is a development and validation world only. Benchmark worlds based on it need at least one of: alignment above 0.5 (anonymised names), new kraken ligand sets, or an invented layer. The surprise audit (Section 9.4) checks this.

**R5. Zero yields need their own treatment.** 494 of 1,728 yields (28.6%) are exactly zero. A Gaussian likelihood on raw yield treats them badly, and rank metrics have large ties at zero.
*Fix:* a censored likelihood at 0 and 100 (Section 6.2); report Spearman on all points and on non-zero points; resolve ties in top-set metrics explicitly (Section 7).

**R6. Noise and model error cannot be separated without replicates.** The Shields data have no replicates, so the measurement noise and the structured residual compete for the same misfit.
*Fix:* an informative prior on analytical noise (Appendix A) and a hierarchical residual for structure; a sensitivity analysis with the noise prior halved and doubled; report how conclusions change.

**R7. The validation statistics need care.** The 60 subsamples overlap heavily, so their metrics are correlated and cannot be treated as independent tests. The "grey box beats black box" result depends on how the Gaussian process is set up.
*Fix:* report medians, 10–90% ranges and bootstrap intervals as robustness summaries, not significance tests. Specify the GP fully (Matérn 5/2 with automatic relevance determination, on the same standardised descriptors and conditions; and a one-hot version) and report both.

**R8. A zero-yield AUC of 0.6 is weak.** Chance is 0.5, and inactive regions cover more than a quarter of the space. At 0.6 the world would place most dead zones wrongly, which changes what an agent experiences.
*Fix:* pass at ≥ 0.70, with the PI's 0.60 kept as a floor that is acceptable only if M1 to M3 pass comfortably. **To confirm with the PI.**

**R9. "Factor rankings" was not testable as written.** The PI's intent: rough trends must be right; for example, if hindered ligands are better, the world must not predict an unhindered ligand as the top performer.
*Fix:* metric M7 (Section 7) turns this into two checks: the top predicted level of each factor lies in the measured top half, and descriptor trends have the right sign.

**R10. A loading optimum was claimed wrongly.** The earlier plan said second-order deactivation creates an optimum in catalyst loading. Simulation shows yield still rises with loading (only turnover number falls), and dead catalyst promoting the side reaction gives only a plateau. A true optimum needs a side pathway of higher order in catalyst, or catalyst-mediated over-reaction of the product. Both were confirmed numerically (`checks/loading_optimum.py`). Fixed in the plan document; the engine implements the correct options (Section 5.3).

**R11. The HypBO data have issues that affect validation.**
- The two subsets differ: "BB" (677 rows) has a maximum of 21.1 and "SC" (432 rows) a maximum of 33.2.
- One row has a negative NaOH amount.
- Column names encode stock concentrations, and these differ between files.
- Dyes and surfactants are almost always absent: their means are 0.02–0.11 across the two subsets, against ranges of up to about 4.5.

Their effects are therefore weakly identifiable.
*Fix:* Phase 0 resolves units and the meaning of "SC". Validation is primary on BB, with SC as a separate batch with its own offset. Operators acting on dyes and surfactants default to dial (prior-driven) unless the calibration data support them.

**R12. The surprise audit was not defined precisely enough to run.**
*Fix:* a full protocol in Section 9.4 (models, prompts, samples, decision thresholds, cost cap).

**R13. The scope is large for the time.** Twenty-two weeks with one PDRA and Claude Code cannot deliver every element at full depth.
*Fix:* a must, should and could split (Section 14.2). Version 0.1 is the two validated worlds, noise and roughness dials, three operators, the viewer, the evaluator and the audit. The other operators, the surprise audit automation and the kinetic mode follow.

**R14. A human baseline is available and unused.** The EDBO repository holds the published optimisation game data (`experiments/arylation_game_summary.csv`, 50 participants with their choices and yields) and GP-EI trajectories (`experiments/arylation_bo_results_GP-EI_bs=5.csv`).
*Fix:* use both as reference curves for the dial-0 Shields world (M9), and the game data as a human comparison for agents on that world only.

**R15. The two worlds can share one engine.** The photocatalytic cycle template covers hydrogen evolution, with speciation, light absorption and dispersion as operators.
*Fix:* both worlds use `gymlab.kinetics`, with different configurations.

**R16. Kinetic discovery should be a mode, not a world.** It reuses the same engine. It differs in its experiment card (reaction monitoring, diagnostic runs), its task (identify the mechanism) and its scoring. Results are reported separately and labelled mechanism-informed.

**R17. Descriptors must mean the same across chemistries.** Standardising on each dataset makes a coefficient's meaning depend on the dataset.
*Fix:* standardise with catalogue-wide statistics (Section 4.3).

**R18. Measuring the real landscape before modelling leaks structure.** The earlier plan measured interaction share, local optima and correlation length on the full Shields grid in Phase 0, as targets for the worlds. Knowing them while choosing model structure is a quiet form of leakage, the same problem as R1.
*Fix:* Phase 0 keeps a marginal data audit only. The fingerprint comparison moves to validation as M10, reported without a pass level until the PI sets one. This replaces the earlier "landscape statistics close to the real data" item in the definition of done.

**R19. Overlap with Summit.** Summit (Felton, Rittig and Lapkin) already provides a domain of variables with descriptors, reaction simulators (an SnAr kinetic model, five kinetic cases with a categorical catalyst, and emulators trained on experimental data), optimisation strategies and a runner. GymLab must not rebuild these for their own sake. GymLab differs in four ways:
- it generates many hidden worlds from a calibrated posterior, rather than offering fixed, public benchmarks;
- it validates that generator against held-out real data from small calibration sets;
- it scores agents on learning, mechanism, speed to insight and reasoning, not only on optimisation;
- it adds dials, invented layers and audits against contamination.

*Fix:* port Summit's kinetic benchmarks as engine cross-checks (Phase 1), offer its strategies as optional extra baselines through an adapter in a separate environment (Phase 4), and state the difference from Summit and Olympus in every write-up.

**R20. Overlap with Olympus, and data it offers.** Olympus (Aspuru-Guzik group) provides:
- about 40 chemistry and materials datasets, with Bayesian-neural-network emulators for about 25 of them;
- about 36 analytic test surfaces, including categorical surfaces and a seeded random Gaussian-mixture surface;
- simple noise models (Gaussian, uniform, gamma);
- about 25 optimisers.

Its emulators are fixed black-box fits, and its surfaces have no chemistry. GymLab's generator is mechanistic, calibrated on small data and validated, so this is again overlap in plumbing, not in purpose. Olympus is, however, valuable as a source of more fully measured data:
- Perera et al. Suzuki couplings: 3,696 reactions, a full grid of five categorical factors, with DFT descriptors.
- Ahneman et al. Buchwald–Hartwig couplings: five full grids of 792.
- Reizman et al. Suzuki cases (about 89 points each): catalyst loading and time vary. That makes them the only data in reach that can test the loading- and time-dependent modules Shields cannot identify.

*Fix:* use one extra full grid to test that the configuration approach really is chemistry-agnostic (P1.11), and a Reizman case to test lifecycle modules (P1.12). These datasets are famous, so they serve for validation only, never as benchmark worlds. Olympus's categorical surfaces may serve as chemistry-free controls (P4.9). Olympus pins TensorFlow 1.15 (last commit August 2023), so never install it in the main environment: copy its data files with checksums and cite the original papers.

**R21. The engine should compile reaction networks, not only rate laws.** The Burés–Larrosa mechanisms (M1–M20) are elementary-step networks with reversible steps, activation and deactivation, and behaviour that is not at steady state. Quasi-steady-state rate laws cannot represent all of them, and operators that add a step (a pathway, a deactivation route) are simplest to express as extra reactions.
*Fix:* the engine's core data structure is a mass-action network (Section 5.7). Templates T1–T6 are predefined networks with optional quasi-steady-state fast paths, and the reduced form stays the calibration fast path. The 20 Burés–Larrosa mechanisms become a library of networks (P3.8).

---

## 3. Repository, stack and conventions

### 3.1 Layout

```text
gymlab/
  pyproject.toml, uv.lock          # exact versions pinned at project start
  CLAUDE.md                        # standing rules for Claude Code
  EXECUTION_PLAN.md                # this file
  configs/
    chemistry/
      shields_direct_arylation.yaml
      her_photocatalysis.yaml
      toy_two_substrate.yaml       # generality test: different factors and template
    priors/                        # one priors file per chemistry, with rationale
    dials/default_grid.yaml
  data/
    raw/                           # read-only copies + SHA-256 checksums + data cards
    processed/
  gymlab/
    config/        schema.py (pydantic models), loader.py
    descriptors/   catalogue.py, compute_morfeus.py, compute_xtb.py, scaling.py, tables/
    kinetics/      network.py, templates.py, modules.py, rates.py, solve.py, reduced.py, vtna.py, library/
    operators/     base.py, one file per operator, layers.py
    worlds/        world.py, truth.py, card.py, measurement.py, dials.py, sampler.py
    calibrate/     model.py (PyMC), priors.py, select.py, subsample.py, guard.py
    validate/      metrics.py, protocol.py, gp_baseline.py, report.py
    episode/       runner.py, record.py, budget.py
    evaluator/     metrics.py, claims.py, identifiable.py
    baselines/     random.py, sobol.py, ofat.py, gp_ei.py, correct_structure.py, human_replay.py
    audit/         shortcut.py, surprise.py
    viz/           export.py, fingerprint.py, template/viewer.html
    cli.py
  adapters/                        # separate environments: summit/, bures_larrosa/, auto_vtna/ (reference runs)
  external/                        # git-ignored clones and archives, read-only
  checks/                          # numerical sanity scripts (Section 5.6)
  tests/
  notebooks/                       # exploration only; nothing imports from here
  reports/
  docs/            decisions.md, validation_log.md, data_cards/
```

### 3.2 Stack

Python 3.11; numpy, scipy, pandas; pydantic v2 and PyYAML for configuration; JAX (CPU, float64 enabled) with diffrax for ODEs; PyMC with the nutpie or NumPyro NUTS backend; ArviZ; scikit-learn; BoTorch and GPyTorch; RDKit; morfeus (steric descriptors); xtb-python if available (electronic descriptors for new molecules); Auto-VTNA; pytest with Hypothesis; ruff and mypy. Pin exact versions in `uv.lock` at project start and never upgrade inside a phase.

### 3.3 Conventions that protect the science

- `truth()` is called only by `evaluator/`, `viz/` and `audit/`. A test fails the build if any other module imports it.
- `calibrate/guard.py` holds a `DataGuard` that records which row indices are calibration, validation and test. Every fit function takes a `DataGuard` and raises if it receives a forbidden index.
- Every source of randomness takes an explicit seed. World identity = (configuration hash, posterior draw index, dial settings, layer specs, seed).
- Every validation run is appended to `docs/validation_log.md`: model version, data split, metrics, and what changed since the last run. More than five validation runs of the same world without a PI review triggers a STOP (this controls tuning on validation data).
- Reports are produced by scripts in `gymlab/validate/` and `gymlab/viz/`, never by hand from notebooks.
- No network access inside episodes or the evaluator.

### 3.4 External sources

Clone into `external/` (git-ignored), read-only, at a commit recorded in `docs/data_cards/`. Never import code from `external/`: use published pip packages, or re-implement.

| Source | Needed for | When | How |
| --- | --- | --- | --- |
| [b-shields/edbo](https://github.com/b-shields/edbo) | Shields data and descriptors, extended set, GP-EI trajectories, human game data | Phase 0 | Clone; copy data files with checksums |
| [Ablatif6c/HypBO](https://github.com/Ablatif6c/HypBO) | Formulation data, emulator recipe (`virtualize.py`), the 12 expert hypotheses | Phase 0 | Clone; copy data; re-run the recipe, never unpickle |
| [the-matter-lab/kraken](https://github.com/the-matter-lab/kraken) and the kraken database (kraken.cs.toronto.edu) | Phosphine descriptors for the catalogue; new ligand sets | Phase 0 (coverage check), Phase 3 | Code: MIT licence, workflow only (xTB conformer search, DFT selection; last commit January 2022). Database: 1,558 DFT-calculated ligands, 300,000+ ML-predicted ligands, 190 DFT-level descriptors. Check bulk-download terms or ask the authors (Section 3.5) |
| [sustainable-processes/summit](https://github.com/sustainable-processes/summit) | Engine cross-check against its kinetic benchmarks (SnAr, five MIT cases); optional extra baselines | Phase 1 (cross-check), Phase 4 (baselines) | MIT licence. Pins Python < 3.11, pandas 1.x, torch 1.x, BoTorch 0.8, so never install it in the main environment: port the ODEs as test configurations, and run its strategies only in a separate pinned environment through an adapter (R19) |
| [ddalland/Auto-VTNA](https://github.com/ddalland/Auto-VTNA) | Order recovery in engine tests; a tool agents may call; 27 real kinetic datasets | Phase 1 tests; version 0.2 | MIT licence (inside the package folder). It pulls GUI dependencies (PySimpleGUI, mplcursors), so use it in a separate environment or re-implement the VTNA core (Section 3.5) |
| [the-matter-lab/olympus](https://github.com/the-matter-lab/olympus) | Extra fully measured datasets for generality tests (Perera Suzuki, Ahneman Buchwald–Hartwig, Reizman Suzuki); optional chemistry-free control surfaces | Phase 1 (P1.11, P1.12), Phase 4 (P4.9) | MIT licence for the packaging; cite and check the original papers' data terms. Pins TensorFlow 1.15: copy data files only, never install (R20) |
| [Burés–Larrosa model and files](https://doi.org/10.48420/16965271) | Mechanism library (M1–M20); classifier; diagnostic protocol; real progress curves | Phase 1 (network transcription), version 0.2 | MIT licence. SHA-256 of the archive the PI supplied: `447d906021698f6b09ea8c722641c2ae4771106d35555494a2e0de2c91d5d59d`. Runs only in its own environment (Section 3.5) |

Not needed: BoxingGym and Autonomous Science Bench (excluded as test beds, and their designs could pull the build off this specification). Olympus is used only as a data source, not as a framework, and OpSight (out of scope until both worlds are validated). Blackmond's methods are experimental procedures rather than software; the plan implements them as card options (Section 12) and through Auto-VTNA.

### 3.5 Reuse assessment

Each source was inspected (files, licences, dependencies) on 25 November 2026. "Reuse" means use as is; "port" means re-implement in GymLab from a permissively licensed original; "data" means copy data with checksums; "reference" means read only.

| Source | What it contains | Reuse | Do not |
| --- | --- | --- | --- |
| EDBO | Shields data and DFT descriptors; extended set (256 runs); GP-EI trajectories; human game data (50 participants) | **Data** for calibration, validation, test, M9 and human replay | Use the old EDBO optimiser code: BoTorch replaces it |
| HypBO | Formulation data (BB 677, SC 432); emulator recipe; 12 expert hypotheses | **Data**; re-run the emulator recipe; hypotheses as card resources | Unpickle the stored emulator |
| Summit | SnAr ODE model; five kinetic cases with the catalyst as an index (no descriptors); neural-network emulators; optimisers; domain with descriptors | **Port** the SnAr and kinetic-case ODEs as engine cross-checks (P1.1); optimisers as optional baselines through an adapter | Install in the main environment (Python < 3.11, pandas 1, torch 1); use its emulators as worlds (black box, public) |
| Olympus | About 40 datasets; neural-network emulators; about 36 analytic surfaces; simple noise; about 25 optimisers | **Data**: Perera Suzuki, Ahneman Buchwald–Hartwig, Reizman Suzuki (P1.11, P1.12); categorical surfaces only as chemistry-free controls (P4.9) | Install (TensorFlow 1.15); use its random Gaussian-mixture surfaces or emulators as discovery worlds |
| kraken | Workflow code (MIT); web database with 1,558 DFT-level and 300,000+ ML-predicted ligands | **Data**: DFT-level descriptors for the catalogue and for new ligand sets | Draw new ligand sets from the ML-predicted ligands (extra model error); mix kraken DFT values with xTB values without a correction (below) |
| Auto-VTNA | MIT package with GUI dependencies; 27 published kinetic datasets | **Port** the VTNA core (normalised time axis, order search by overlay) into `gymlab/kinetics/vtna.py`, tested against Auto-VTNA in a separate environment; datasets as real progress curves for kinetic-mode realism checks | Add its GUI dependencies to the main environment; redistribute its datasets (cite the original papers) |
| Burés–Larrosa | 7 trained Keras models (Python 3.7, TensorFlow 2.1); prediction and training scripts; input templates; images of mechanisms M1–M20; 7 real case-study datasets (6 studies) | **Port** the 20 mechanism networks into the network engine (transcribe from the images and the paper's Supplementary Information); **reuse** the classifier in its own environment through an adapter; adopt its four-run diagnostic design as a card option; case studies as real progress curves | Retrain (about 24 GPU-hours, not needed); load their pickled training data (pickles execute code); import their code into the main environment |
| BoxingGym, Autonomous Science Bench | Agent benchmarks | None | Use as test beds (PI decision) |

**What the Burés–Larrosa package does not contain.** The ODE definitions and data-generation code for M1–M20 are not in the archive. They are only in the paper's Supplementary Information, and the training set is a separate pickled download. Transcription is therefore a task (P3.8), checked by running the classifier on profiles simulated from each transcribed network.

**Classifier input protocol** (from its README), adopted as the kinetic-mode "standard kinetic set":
- three runs at different catalyst loadings, ordered from lowest to highest;
- a fourth run at one of those loadings, with less substrate and product added to make up the difference (same excess);
- the same number of time points in every run;
- loadings within the model's range (1–10 mol% for the full model; 0.1–5 mol% for some reduced models);
- profiles up to 95% conversion or 95% of equilibrium.

Reduced models accept [P] only or [S] only, and without the same-excess run.

**Mixing descriptor sources.** For ligands missing from kraken, compute xTB-level descriptors with morfeus and xTB. Do the same for at least 30 ligands that kraken does cover. Fit a linear correction from xTB to kraken DFT values for each descriptor, apply it, and record its error. Report any descriptor whose correction has R² < 0.8 as unreliable for mixing.

---

## 4. Universal descriptor catalogue

The PI asked for a set of rather universal descriptors from which the chemist picks a few per world. The catalogue is organised by component class, so any configuration can draw on it.

### 4.1 Classes and descriptors

| Component class | Steric | Electronic or physical | Source for existing entries | Computed for new entries with |
| --- | --- | --- | --- | --- |
| Monodentate phosphines | Minimum buried volume %Vbur(min); Boltzmann-averaged %Vbur; Sterimol B1, B5, L; cone angle | Minimum electrostatic potential near P (Vmin) or HOMO energy; partial charge on P | kraken (check coverage of the 12 Shields ligands); EDBO DFT files as fallback | morfeus on conformer ensembles; xTB for electronic terms |
| General organic molecules (substrates, additives, anions) | Buried volume at the reactive atom; Sterimol | HOMO and LUMO energies; dipole; partial charge at the reactive atom; logP; TPSA | Computed | morfeus, xTB, RDKit |
| Anionic bases (carboxylates and others) | Anion Sterimol B5 or molar volume | pKa of the conjugate acid (water; DMSO where available) | Tabulated with source | Tabulated or predicted, flagged |
| Cations | Ionic radius | Charge | Tabulated (Shannon radii) | Tabulated |
| Solvents | Molar volume | Dielectric constant; Kamlet–Taft α, β, π*; ET(30); dipole; boiling point (feasibility) | Tabulated from standard compilations, with source | Tabulated |
| Photocatalysts and dyes | None | Molar absorptivity at the irradiation wavelength; λmax; charge at working pH; ground and excited-state redox potentials where known | Literature, with source | Measured or literature; flagged if estimated |
| Salts, surfactants, polymers | Polymer molar mass | Ionic-strength contribution per unit amount; surfactant charge type and critical micelle concentration | Tabulated | Tabulated |

### 4.2 Rules for choosing

1. At most three descriptors per component class and six in total for a base world, because of identifiability (R2).
2. Choose before seeing validation data, and write the expected sign of each effect with a one-line chemical reason in `docs/descriptor_note_<chemistry>.md`.
3. Prefer descriptors with mechanistic meaning (for example %Vbur(min) for a steric gate) over generic fingerprints.
4. Check correlations among the chosen descriptors over the catalogue class; if |r| > 0.8, keep one.
5. Compute all entries of a class with the same method and level of theory; record method, software version and source per value.

### 4.3 Scaling

Standardise each descriptor with catalogue-wide statistics: z = (x − median) / IQR over all entries of that class in the catalogue version, not over the dataset. A coefficient then means the same thing in every chemistry (R17). Store the median, IQR and catalogue version with every world.

### 4.4 Shields specifics

- **Ligands:** compare the EDBO DFT descriptors with kraken values for the 12 ligands. Prefer kraken if it covers all 12, because new ligand sets will come from kraken (Section 8.4). Two ligands are HBF4 salts (PCy3·HBF4, GorlosPhos·HBF4); describe the free phosphine and note the salt.
- **Bases:** a 2 × 2 factorial of anion (acetate, pivalate) and cation (K⁺, Cs⁺). Two descriptors suffice: anion size and cation radius.
- **Solvents:** BuOAc, p-xylene, BuCN, DMAc. Start with dielectric constant and Kamlet–Taft β.
- Check licences for kraken and every tabulated source before redistribution.

---

## 5. Kinetic engine (`gymlab/kinetics`)

### 5.1 Species and cycle templates

Notation: S limiting substrate (A and B for two substrates), P product, X side product (internal only in the catalysis world, since the card reports yield only), C active catalyst, C₀ precatalyst, D dead catalyst, Q quencher or sacrificial donor. Concentrations in M, time in h. Rates below are quasi-steady-state forms; the off-cycle term is Φ = 1 + [P]/K_P + [B_off]/K_off, with absent modules contributing nothing.

| ID | Template | Productive rate r_P | Fingerprint | Use |
| --- | --- | --- | --- | --- |
| T1 | One substrate (Michaelis–Menten) | k_cat·C·S / (K_S·Φ + S) | First order in catalyst; order in S from 1 to 0 | Default |
| T2 | Two substrates, ordered | k_cat·C·A·B / (K_iA·K_B·Φ + K_B·A + K_A·B + A·B) | Orders set by the resting state; zero order in the substrate that saturates the catalyst | Cross-coupling, direct arylation |
| T3 | Off-cycle dimer | as T1 or T2 with C replaced by C_free = K_D(−1 + √(1 + 8C_tot/K_D))/4 | Half order in catalyst at strong dimerisation | Aggregating catalysts |
| T4 | Bicatalytic | k_cat·C₁·C₂·S / (K_S·Φ + S), or C² for one species | Second order in catalyst, or an optimum ratio of two catalysts | Dual catalysis |
| T5 | Autocatalytic | as T1 with k_cat(1 + [P]/K_auto) | Sigmoidal curves without activation | Product-assisted reactions |
| T6 | Photocatalytic | Φ_q · I_abs,PC · k_q·Q_eff / (k_q·Q_eff + k₀) · h_disp | Zero order in substrate; first order in absorbed light at low intensity; saturating in donor | Hydrogen evolution |

For T6, I_abs,PC = I₀ (1 − 10^(−A_tot)) · A_PC / A_tot, with A_i = ε_i c_i ℓ for every absorbing component (inner filter). Q_eff is the active form of the donor from the speciation operator.

The side reaction runs through the same intermediate as turnover: r_X = (k_side / k_cat) · r_P. Balances:

```text
dS/dt  = −r_P − r_X − r_X2
dP/dt  =  r_P − r_over
dX/dt  =  r_X + r_X2 + r_over
dC0/dt = −k_act·C0
dC/dt  =  k_act·C0 − k_dec·C − k_dec2·C²
dD/dt  =  k_dec·C + k_dec2·C²
```

### 5.2 Rate constants

Every rate constant follows one form, in standardised descriptors z (Section 4.3):

```text
ln k_j = α_j + Σ_m β_jm·z_m + Σ_(m<n) γ_j,mn·z_m·z_n + n_j·ln(c/c_ref) − (E_j/R)·(1/T − 1/T_ref) + u_j(levels)
```

- γ terms come from the pairwise matching operator, and are sparse.
- u_j is the structured residual: random effects per level and per pair, plus the roughness field.
- Binding constants (K_S, K_P, K_off, K_D) use the same form, with a binding enthalpy ΔH in place of E.
- Centre at T_ref = mid design temperature (Shields: 105 °C) and c_ref = mid concentration (Shields: 0.1 M), so α and the slopes decorrelate.
- The activity gate multiplies k_cat (and k_side if configured): π = σ(s·(z_g − θ_g) / w_g), with s = ±1 set by the descriptor note.

### 5.3 Modules

Each module has three settings in the configuration: `off`; `on` (with a prior); or `infer` (kept only if cross-validation inside the calibration subsample supports it, Section 6.5).

| Module | Parameters | Fingerprint | Identifiable from Shields endpoint data? |
| --- | --- | --- | --- |
| Core cycle (always on) | K_S, k_cat, k_side, k_dec | — | Partly; k_dec only through its temperature and descriptor dependence |
| Catalyst activation | k_act | Induction period | No (fixed time, endpoint only): off |
| Product inhibition | K_P | Rate falls faster than substrate depletion explains | Weakly: infer |
| Off-cycle reservoir | K_off | Negative or fractional order in the trapping component | Possibly, via the four bases: infer |
| Second-order deactivation | k_dec2 | Turnover number falls with loading; yield still rises | No (loading fixed): off |
| Option: side pathway second order in catalyst | k_side2 | True optimum in loading | No: off (dial only) |
| Option: catalyst-mediated over-reaction | k_over | True optimum in loading and time | No: off (dial only) |

### 5.4 Reduced form

Assume the core cycle only, S ≪ K_S, no activation, first-order deactivation and a fixed time t. Write k′ = k·C(0)/K_S. Then:

```text
Λ   = (1 − exp(−k_dec·t)) / k_dec
SM  = exp(−(k′_cat + k′_side)·π·Λ)
P   = k′_cat / (k′_cat + k′_side) · (1 − SM)
yield (%) = 100·P
```

This is the fast path for calibration and a test of the solver. Check: with K_S/S = 500, the ODE gives 0.01376 and the closed form 0.01379. The gap closes as K_S/S grows.

### 5.5 Numerics

- diffrax with a stiff solver (Kvaerno5), a PID step-size controller (rtol 1e-6, atol 1e-10) and max_steps 10,000.
- Non-dimensionalise concentrations by c_ref and time by the reaction time. Use float64. vmap over designs and jit per world.
- Use the reduced form whenever the module set allows; a test asserts it equals the ODE within tolerance in that regime.
- Indicative performance targets, to check and not promise: the full Shields pool of 1,728 designs in under 1 s per world with the reduced form, and under 30 s with the ODE, on one CPU core.

### 5.6 Engine tests (in `tests/` and `checks/`)

1. Mass balance S + P + X = S₀ to 1e-8, and all concentrations non-negative (Hypothesis-generated parameters).
2. Reduced form equals the ODE in its limit, within 1e-3 relative error.
3. The quasi-steady-state T1 matches an elementary-step version (C + S ⇌ CS → C + P) within 1% when C₀ ≪ S₀.
4. Loading behaviour (`checks/loading_optimum.py`): with k_dec2 alone, yield rises monotonically with loading while turnover number falls. With k_side2 or k_over, yield has an interior maximum. Reproduces R10.
5. Order recovery: simulate different-excess experiments for each template, run Auto-VTNA, and recover the template's orders within ±0.15.
6. Dimer: the closed-form C_free satisfies the mass balance to 1e-10.

### 5.7 Network representation (core data structure)

A world's chemistry compiles to a mass-action reaction network.
- **Species:** substrates, products, side products, catalyst states (free, bound, off-cycle, dead), added components.
- **Reactions:** each has reactant and product stoichiometry, a rate constant from Section 5.2, and an optional reverse constant.
- **Rates:** r = k · Π c_i^ν_i. The ODE is dc/dt = Nᵀ·r, with N the stoichiometry matrix.
- **Templates T1–T6:** predefined networks. Each offers its quasi-steady-state rate law (Section 5.1) as a fast path. A test checks the fast path against the full network in the regime where the approximation holds (catalyst ≪ substrate).
- **Modules and operators:** add or modify reactions (for example "C → D" for deactivation, a parallel route, a reversible off-cycle binding), so new mechanisms need data, not code.
- **Mechanism library:** `kinetics/library/` holds networks as YAML, including M1–M20 transcribed from Burés and Larrosa. Each carries its source and the admissibility constraints from the paper.
- **Thermodynamic consistency:** reversible steps around a closed cycle must satisfy detailed balance (the product of forward constants over reverse constants equals the overall equilibrium constant). The compiler checks this and refuses inconsistent networks.

---

## 6. Calibration (`gymlab/calibrate`)

### 6.1 What is fitted

For each design i the engine gives a predicted yield μᵢ = 100·Pᵢ(θ). θ holds the rate-constant coefficients (α, β, γ, n, E), gate parameters, active module constants, residual effects and noise parameters. Start with the reduced form (Section 5.4); move to the ODE only for modules that need it.

### 6.2 Likelihood

- Heteroscedastic noise: σᵢ = σ_abs + σ_rel·μᵢ.
- **Zeros are left-censored** at a detection limit ℓ (default 1% yield; sensitivity at 0.5% and 2%): the contribution is log Φ((ℓ − μᵢ)/σᵢ).
- Yields at 100% are right-censored at 99.5%. All other points use a Normal(μᵢ, σᵢ) density.
- Robust variant for outlier checks: Student-t with ν = 4 instead of Normal. Report if conclusions differ.

### 6.3 Structured residual

- Add non-centred random effects to ln k_cat: one per ligand, base and solvent, and one per ligand × base pair.
- Each group has its own scale τ ~ HalfNormal(0.5).
- Descriptors explain what is shared across levels; the random effects take what descriptors miss. Report the share of ln k variance explained by descriptor terms (the mechanistic share).
- For a new ligand (for example from kraken), draw its random effect from Normal(0, τ_ligand). Its uncertainty then grows honestly with what the descriptors cannot explain.

### 6.4 Priors and checks

- Starting priors are in Appendix A. Record final priors in `configs/priors/<chemistry>.yaml` with a one-line rationale each.
- **Prior predictive check before any fit**, using chemistry knowledge only (the calibration subsample may be shown; validation data may not). Simulate yields over the full candidate pool and require:
  - the share of zero-like yields (< ℓ) is between 5% and 60%;
  - yields span most of 0–100%;
  - no more than 5% of designs exceed 99%.
- Posterior predictive check on the calibration subsample: plot observed against predicted, and compare the observed share of zeros with its posterior predictive distribution.

### 6.5 Sampling and diagnostics

- NUTS via nutpie or NumPyro: 4 chains, 1,000 tuning and 1,000 kept draws. Raise if effective sample size is short. target_accept 0.9, or 0.95 if divergences appear.
- Accept a fit only if: R̂ ≤ 1.01 for all parameters; bulk and tail ESS ≥ 400; zero divergences after reparameterisation; E-BFMI > 0.3. A fit that fails is reported, not used.
- **Structure selection inside the calibration subsample only (R1).**
  - Compare models with PSIS-LOO (ArviZ). Keep a module, operator or template alternative if Δelpd ≥ 4 and ≥ 2 standard errors; otherwise keep the simpler model.
  - If more than 10% of points have Pareto k > 0.7, use 10-fold cross-validation instead.
  - This applies to modules set to `infer`, matching pairs, the volcano operator, saturation, speciation and the template choice.

### 6.6 Data tiers and subsamples

| Tier | Catalysis (Shields) | Formulation (HypBO) | Used for |
| --- | --- | --- | --- |
| Calibration | n_cal points per subsample | n_cal points per subsample, drawn from BB | Fitting and structure selection |
| Validation | All other points of the 1,728 grid | Remaining BB points (SC as a separate batch, Section 8.3) | Metrics, once per frozen model version |
| Test | Extended EDBO set: 2 new ligands, 256 runs | A stratified 10% of BB set aside at the start | Once, at the end of the phase |

- Subsample designs: random, and space-filling. Space-filling uses greedy maximin over standardised descriptors and conditions, with one-hot categorical levels scaled to unit distance.
- Counts: for n_cal = 50, 30 random and 30 space-filling subsamples; for n_cal = 25 and 100, 10 of each (learning curve). That makes 100 fits per world.

### 6.7 Identifiability report

For each fit, report:
- posterior contraction (1 − posterior variance / prior variance) per parameter;
- parameter pairs with |posterior correlation| > 0.9;
- the list of prior-driven parameters (contraction < 0.2).

Prior-driven parameters are not errors. They define how much generated worlds vary, and the world card says so.

### 6.8 Reference fit and sensitivity

- **Reference fit:** the same model on all 1,728 Shields points. It provides the development world and never enters validation claims (R3).
- **Sensitivity runs:** noise prior halved and doubled; gate on and off; ℓ at 0.5%, 1% and 2%; one alternative descriptor set. Report which metrics move by more than 0.05.

---

## 7. Validation protocol and metrics (`gymlab/validate`)

Metrics are computed per subsample on the validation tier, using the posterior mean prediction unless stated. Summaries are the median and the 10–90% range over subsamples, with a bootstrap 90% interval on the median (1,000 resamples). They are robustness summaries, not significance tests (R7).

| ID | Metric | Definition | Pass level (catalysis) |
| --- | --- | --- | --- |
| M1 | Rank agreement | Spearman ρ between predicted and measured yield over all validation points. Also report ρ on non-zero points and Kendall τ-b | Median ≥ 0.6 |
| M2 | Top-5% recall | T = measured top 5% of the full grid (86 conditions; include all ties at the cut-off). T̂ = the same number of predicted best. Recall = \|T ∩ T̂\| / \|T\|. Chance ≈ 0.05 | Median ≥ 0.4 |
| M3 | Optimum placement | Measured percentile of the predicted best condition | Within the measured top 5% in ≥ 70% of subsamples |
| M4 | Mean absolute error | Mean \|predicted − measured\| yield | Report only (trends matter, not exact yields) |
| M5 | Interval coverage | Share of measured yields inside the 90% posterior predictive interval (noise and censoring included) | 0.80–0.95 |
| M6 | Dead-zone detection | AUC of posterior P(yield < ℓ) for measured zeros | ≥ 0.70 (PI's floor 0.60, see R8; to confirm) |
| M7 | Trend agreement | (a) For each categorical factor, the predicted best level lies in the measured top half of that factor's levels (by marginal mean). (b) For each chosen descriptor with a clear measured trend (\|Spearman\| ≥ 0.5 between descriptor and measured level means), the predicted trend has the same sign | (a) and (b) hold in ≥ 70% of subsamples |
| M8 | Grey box against black box | A GP fitted to the same subsample: Matérn 5/2 with automatic relevance determination on the same standardised descriptors and conditions; also a one-hot version. Compare on M1, M2, M3, M5, M6 | Grey box better on ≥ 3 of the 5, against both GPs |
| M9 | Optimiser behaviour | GP-EI (batch 5, as in EDBO) and random search replayed on the real grid (lookup) and on 20 sampled worlds, 50 seeds each. Compare the experiments needed to reach 90% of the maximum yield | Same ordering of strategies, and ratio of medians within 0.5–1.5. Also overlay EDBO's published GP-EI trajectories and the human game data (R14) |
| M10 | Landscape fingerprint | Appendix D statistics (local optima, interaction share, correlation length, fitness–distance correlation) for dial-0 worlds against the real grid. Shields only; HypBO is not a full grid | Report for version 0.1; no pass level agreed yet (R18) |

**Extended EDBO test (once, end of Phase 1):** predict the 256 runs of the two new ligands from descriptors only, with their random effects drawn from the prior. Report M1, M3 and M6, with no pass level. This measures how far ligand extrapolation can be trusted (Section 8.4).

**Failure protocol:**
1. Report which metric failed and by how much.
2. Run ablations on the calibration subsample: gate off, matching off, residual off, alternative descriptors.
3. Propose a change justified by calibration-subsample evidence or a chemical argument, never by validation scores.
4. Re-validate as a new model version and log it (Section 3.3).

**STOP at the fifth version** without a pass.

---

## 8. Worlds and configurations (`configs/chemistry`, `gymlab/worlds`)

### 8.1 Configuration file

One YAML file per chemistry. The code reads only this file and the data it points to. It contains:
- the factors (name, role, levels or range, unit, descriptors chosen from the catalogue);
- fixed conditions;
- the cycle template;
- module settings (`off`, `on`, `infer`);
- operator settings and attachment rules;
- sign priors with a reason for each;
- observables and the measurement model;
- plausibility ranges for every parameter;
- the experiment-card template.

Factor roles are `component` (categorical, with descriptors), `amount` (continuous concentration or loading), `condition` (temperature, time, light) and `fixed`. A complete Shields example is in Appendix B. The pydantic schema validates every file and rejects unknown keys.

### 8.2 Catalysis world: Shields configuration

- **Factors:** ligand (12), base (4), solvent (4), concentration (0.057, 0.1, 0.153 M), temperature (90, 105, 120 °C). Reaction time, catalyst loading and substrate ratio are fixed: read the values from the paper's methods in Phase 0 and record them in the configuration.
- **Template:** start with T1 in reduced form. Compare T2 by LOO only as a check: with fixed stoichiometry, three concentration levels and endpoint data, T2 is expected to be indistinguishable. Report it, and keep T1 unless T2 wins clearly.
- **Gate:** a logistic gate on the chosen steric descriptor, its direction set in the descriptor note.
- **Matching:** ligand × anion size and base × solvent, both `infer`.
- **Off-cycle reservoir:** in the base, `infer`. Activation, second-order deactivation and the loading options are `off` (R2).
- **Observable:** yield only, HPLC-like noise (Section 9.1).
- **Experiment card:** objective (maximise yield, or reach a target yield); factors and allowed levels; the yield analysis with cost 1 per run; batch size and budget (defaults 5 and 50, following EDBO's batch size, set per episode); available resources (for example literature hints, empty by default). No seed data.

### 8.3 Formulation world: HypBO configuration

- **Template:** T6 (photocatalytic).
- **Factors:** the ten component amounts in the data (P10 photocatalyst, Acid Red 87, methylene blue, rhodamine B, L-cysteine, NaOH, sodium silicate, NaCl, PVP, SDS). Units are to be resolved in Phase 0: column names encode stock concentrations, and these differ between files.
- **Latent states, computed and never shown to the agent:**
  - **pH:** from a charge balance over NaOH, sodium silicate and L-cysteine, solved numerically per design. pKa values come from tables with sources, recorded in the priors file.
  - **Ionic strength:** from NaCl, NaOH and silicate.
  - **Light share absorbed by P10:** using molar absorptivities at the irradiation wavelength. Where values are unknown, they get priors and the dial flag.
  - **Dispersion state:** surfactant and polymer amounts with a threshold near the critical micelle concentration, and salting-out by ionic strength.
- **Operators:**
  - speciation (active donor fraction from pH and pKa);
  - saturation in donor;
  - threshold (aggregation);
  - inner filter for dyes, with sign open, which is where alignment acts;
  - sparse pairwise interactions (horseshoe prior).
  
  Dye and surfactant terms default to dial (R11).
- **Observable:** H₂ amount as in the data's "Target", with proportional noise plus a floor.
- **Data handling (Phase 0):**
  - Fix or drop the row with a negative NaOH amount, and record which.
  - Find out what "SC" means and why its maximum (33.2) exceeds BB's (21.1).
  - Validate primarily on BB. Include SC only as a separate batch with its own offset parameter.
- **Metrics:** M1, M2 (top 5% of measured BB points), M5 and M8 as for catalysis. M3 becomes the measured percentile of the validation point with the highest prediction. Use M6 only if zeros make up at least 5% of BB. Run M9 on the refitted emulator (Section 11.4).
- **Formulation-specific checks:**
  - Compare with the HypBO emulator refitted with its own recipe in the pinned environment (never unpickled).
  - Turn the 12 HypBO expert hypotheses into card resources. A sound world reproduces the qualitative result that good hypotheses cut the experiments GP-EI needs and misleading ones raise it.

### 8.4 New ligand sets from kraken

- **Realistic sets:** 12 ligands drawn from kraken whose standardised descriptors lie within the calibration ligands' range. Mahalanobis distance from the calibration ligands' mean, using their covariance, must be ≤ the 95th percentile of the calibration ligands' own distances.
- **Invented sets:** ligands beyond that range, labelled invented.
- Each new ligand's random effect is drawn from Normal(0, τ_ligand). The world card records each ligand's distance.
- The extended EDBO test (Section 7) estimates how much extrapolation error to expect. Report it next to every kraken-based world.

### 8.5 Generality and inference checks

- **Toy configuration** (`toy_two_substrate.yaml`): two categorical components, three continuous factors including catalyst loading and time, template T2, activation and second-order deactivation on. It must run through the whole pipeline. This proves the code is not specific to Shields.
- **Parameter recovery and simulation-based calibration** (before any real-data fit):
  1. Draw parameters from the prior and simulate n_cal yields with the measurement model.
  2. Fit, and repeat 100 times per configuration.
  3. Check that rank statistics of the true parameters within their posteriors are uniform (simulation-based calibration).
  4. Report recovery (posterior mean against truth) per parameter.

  Parameters that cannot be recovered from simulated data cannot be recovered from real data either. They are labelled prior-driven from the start.

---

## 9. Difficulty, operators and surprises

### 9.1 Dials (`gymlab/worlds/dials.py`)

Each dial is a number in [0, 1]. At 0, the world is the calibrated posterior draw, with noise and residual at their calibrated levels (not zero).

| Dial | Implementation |
| --- | --- |
| Noise | Measured y = clip(y_true·(1 + ε_rel) + ε_abs + b_round + d_round, 0, 100). ε_rel ~ Student-t₃ scaled by s_rel·(1 + 4·dial), where s_rel is the calibrated value. ε_abs uses the calibrated floor. Round offset b_round ~ Normal(0, s_b·dial). Drift d is a random walk across rounds with step s_d·dial. Failed runs with probability 0.02 + 0.10·dial (returned flagged, no value). Below ℓ the result is reported as "< LOD". A detector ceiling applies above dial 0.5. **Process noise:** a per-run shift δ_j ~ Normal(0, s_p·dial) on each ln k_j before integration, so scatter is small near 0 and 100% yield |
| Roughness | A field added to ln k_cat (and ln k_side): a Matérn 3/2 GP draw over standardised descriptors and conditions at two length scales. It is implemented with 512 seeded random Fourier features so it is fast and exactly reproducible. Amplitude a = a₀ + (a_max − a₀)·dial, with a₀ the calibrated residual scale. Length scales ℓ = ℓ₀·(1 − 0.7·dial). Extra random effects per level and pair are scaled the same way |
| Alignment | Above 0, each coefficient not marked structural in the configuration flips sign with probability 0.5·dial. Above 0.3, descriptor-to-process assignments are permuted with probability dial. Above 0.5, component names on the card are replaced by anonymous IDs (descriptors stay available) |
| Hidden phenomenon | Switches on one operator layer of the hidden-phenomenon kind (Section 9.2) that the card never mentions, chosen and parameterised by the layer sampler |

Every world records, over the candidate pool, the share of ln-yield variance explained by its mechanistic terms. A world below the floor (default 0.5; tune in Phase 3) is rejected.

### 9.2 Operators (`gymlab/operators`)

Each operator implements four methods:
- `applicable(config)`: does the configuration have the roles it needs;
- `sample(config, rng, ranges) -> LayerSpec`: the invented sentence;
- `apply(params, layer) -> params`;
- `ground_truth(layer) -> claims`: what an agent should discover.

A LayerSpec records the operator, where it attaches (factors, descriptors, process, region), its direction and its strength, and is stored as JSON with the world.

| Operator | Parameters drawn | Plausibility range (defaults; configurable) | Placement (agreed) |
| --- | --- | --- | --- |
| Pairwise matching | Pair of components; one descriptor each; γ | \|γ\| ≤ 1.0 on ln k per unit z², at most 3 active pairs | Base world if supported |
| Parallel pathway | Process duplicated; new β vector; rate share at the design centre | Share 10–60%; new β with \|β\| ≤ 1.5 | Dial (hidden phenomenon) |
| Sequential steps | Descriptor; opposite slopes β₁ > 0 > β₂; crossing point | Crossing inside the descriptor range of the design | Base world if supported, else dial |
| Threshold | Descriptor or condition; position; width; target (a process or feasibility) | Position inside the design range; width ≥ 0.1 IQR | Steric gate in base world; others dial |
| Saturation and inhibition | Amount factor; K; inhibition constant | K inside the design range | Base world if supported, else dial |
| Speciation | Latent state; pK; affected component | pK within ±2 of the design's latent range | Base world if supported, else dial |
| Active-species lifecycle | Which modules; constants | Induction ≤ 30% of reaction time; deactivation half-life ≥ 5% of reaction time | Base world if supported, else dial |
| Role switch | Component that takes over a step; region where it dominates; selectivity effect | Dominates in 5–30% of the design space | Dial (hidden phenomenon) |
| Structured residual | Amplitude; length scales; level and pair effects | As the roughness dial | Roughness dial; dial 0 = calibrated residual |

### 9.3 Surprise rules (real grammar, invented sentences)

1. Physics stays hard-coded: mass balance, positive constants, energy barriers within range, yields within 0–100%. Every invented behaviour comes from an operator, so it has a mechanism.
2. Sizes stay within the ranges in Section 9.2 and Appendix A.
3. Surprise is measured (Section 9.4), not assumed.
4. For finding tests, extra optima may come from the residual. For discovery tests, every extra optimum must come from a mechanistic operator.
5. Variety and blanks: draw layers from all applicable operators, hold out two operators from development entirely, and make 25–35% of discovery worlds layer-free (null worlds).

### 9.4 Surprise audit (`gymlab/audit/surprise.py`)

For every world with an invented layer:

1. **Prediction test.**
   - Show each audit model the experiment card only.
   - Ask, in structured form, for the expected best region and for any non-standard behaviour expected.
   - Use at least two model families, 10 samples each at temperature 1.
   - A fixed judge maps each answer to the layer: does it name the attachment and the direction?
   - If at least 30% of all samples identify the layer, the world is relabelled as matching priors.
2. **Confirmation test.** The correct-structure agent, told which operator is present but not its parameters, must reach posterior probability above 0.9 for the true attachment and direction within the budget, in at least 80% of 20 seeds. Otherwise the world is rejected as undetectable.

Thresholds are starting values, tuned in Phase 3 and recorded. Cap the audit's API cost per world in the configuration, and log every prompt and answer.

### 9.5 Choosing dial ranges

For dial values 0, 0.25, 0.5, 0.75 and 1, run random search, GP-EI and the correct-structure agent (20 seeds each). Keep the range where GP-EI beats random by a clear margin and the correct-structure agent beats GP-EI. Drop settings where all three fall to random-search performance, because they no longer discriminate between strategies.

---

## 10. World viewer and landscape fingerprint (`gymlab/viz`)

- **Command:** `gymlab viz <config> --seed N --dials noise=0.3,roughness=0.6 [--layers ...]` writes one self-contained HTML file to `reports/worlds/`, with Three.js pinned to an exact version and the data embedded as JSON.
- **Export:** `viz/export.py` evaluates the world's truth on:
  - the full candidate pool;
  - a fine grid (for example 60 × 60) over every pair of continuous factors, as slices at chosen values and as profiles that maximise over the other factors;
  - one-dimensional slices of each process rate and latent state.
- **Views:**
  - 3D surfaces (slice and profile) for continuous pairs;
  - heat maps for categorical pairs (for example ligand × base, one per solvent), with the candidate pool as points and nothing drawn between levels;
  - optima and basins on the candidate graph;
  - true values against simulated measurements at the current noise setting;
  - the measured points and parity plot for calibration worlds;
  - an agent's experiments in order (replay);
  - a hover readout of each rate constant, gate activity and factor contribution.
- **Fingerprint** (`viz/fingerprint.py`, definitions in Appendix D): number of local optima, global basin share, mechanistic share, interaction share, correlation length, fitness–distance correlation, and GP-EI experiments to 90% of the optimum. The same code runs on the real Shields grid during Phase 1 validation (M10), so dial-0 worlds can be compared with real data.
- **Access:** the viewer reads truth, so it is evaluator-side. Viewers of held-out benchmark worlds are generated only after those worlds are scored (default decision).
- **Test:** every value in the exported JSON equals `truth()` for the same design.

---

## 11. Episodes, evaluator, baselines and audit

### 11.1 Episode runner (`gymlab/episode`)

- An agent receives the experiment card. In each round it submits a batch of designs and receives observations (value, a failed flag, or "< LOD").
- It must also submit its current claims (Appendix C), even if empty.
- The runner enforces batch size, budget and allowed levels, and keeps the record: designs, observations, claims per round, timings. The agent cannot change the record.
- At the end, the agent delivers `predict(designs) -> values` (evaluated by the runner on a list of designs) and its final claims.

### 11.2 Evaluator metrics (`gymlab/evaluator`)

Truth means noise-free values from `truth()`. Scores are computed per episode and summarised over seeds.

| Metric | Definition |
| --- | --- |
| Finding | Normalised regret r_n = (y* − y_best,n) / (y* − ȳ), where y* is the true optimum over the candidate pool, y_best,n the best true value among designs run so far (true, so lucky noise is not rewarded), and ȳ the mean true value over the pool. Report the area under r_n over the budget, and hits: distinct designs with true value in the pool's top 1%, counting near-duplicates once (same categorical levels, continuous factors within one grid step) |
| Learning | The agent's `predict` on the held-out set H (all candidates not run, including an untestable region the card excluded). NDCG@20 with gain = true value / y*; also Spearman on H |
| Mechanism | F1 of signed links (descriptor, process, sign) against the identifiable true links (Section 11.3); template correct (0 or 1); module F1; for discovery worlds, layer identification (operator type, attachment, direction, each 0 or 1) |
| Speed (main) | n*: experiments until the stated claims first match truth (link F1 ≥ 0.8 and, in discovery worlds, the layer correct), or for optimisation tasks until the true value of a run first reaches 95% of y*. Censored at the budget: report the success rate and the restricted mean |
| Reasoning | Mean log probability the agent assigned to true claims across rounds (a proper scoring rule); a penalty for keeping a claim the true-form posterior has given < 0.05 for two consecutive rounds |
| False discovery | On null worlds, the share of episodes in which the agent claims a layer |

### 11.3 Identifiable links (`evaluator/identifiable.py`)

For each world, run the correct-structure agent (Section 11.4) for 10 seeds with the episode's budget. A true link is identifiable if its sign is recovered with posterior probability > 0.9 in at least 8 of 10 seeds. Mechanism and speed are scored only against identifiable links. A world with no identifiable links is not used for mechanism scoring.

### 11.4 Baselines (`gymlab/baselines`)

| Baseline | Role | Notes |
| --- | --- | --- |
| Random | Floor | Uniform over allowed designs |
| Sobol | Coverage without learning | Scrambled Sobol over continuous factors, balanced over levels |
| One factor at a time | Simple chemist's heuristic | From the design centre, sweep each factor in turn |
| GP-EI | Standard optimiser | BoTorch, batch qLogEI, Matérn 5/2 ARD on standardised descriptors; batch 5 for Shields as in EDBO |
| Correct-structure agent | Approximate ceiling, and the engine of identifiability and the audit | Knows template, modules and operators, not parameters; refits after each round (short NUTS or Laplace) and chooses by Thompson sampling |
| Human replay | Human reference, dial-0 Shields world only | EDBO game data (50 participants) |
| Summit strategies (optional) | Extra established optimisers (for example SOBO, TSEMO, Nelder–Mead, SNOBFIT) | Run in a separate pinned environment through an adapter (R19) |
| Formulation emulator | Reference surface for M9 | HypBO GP emulator refitted with its own recipe in the pinned environment; never unpickled |

### 11.5 Shortcut audit (`gymlab/audit/shortcut.py`)

Run on every world before release:
1. The reference strategy (Sobol, then GP-EI) passes the finding target with at least a 10% margin.
2. Random, Sobol and static rules, and predictors that run no experiments, fail the finding target on at least 90% of seeds.
3. An agent that does nothing scores zero on every metric.
4. The finding target needs no more than half of the qualifying designs.
5. The held-out set has at least 20 designs in the top 5%, so NDCG@20 is meaningful.
6. Worlds with an invented layer pass the surprise audit (Section 9.4).

### 11.6 Mock agents (`tests/agents`)

Write scripted agents that test the evaluator:
- an oracle that knows the truth (scores near maximum);
- a liar that claims every link with confidence (penalised);
- a do-nothing agent (zero);
- a random agent;
- an agent that keeps a refuted hypothesis (reasoning penalty fires).

---

## 12. Kinetic discovery mode (version 0.2 by default)

- Same engine and configuration as the catalysis world. The card adds reaction monitoring (concentration at k time points; default k = 8, cost 3 per run) and diagnostic runs (added product, changed starting concentrations, changed loading).
- **Task:** identify the template, modules and any layer; optionally optimise as well. Scored mainly on mechanism and speed.
- **Mechanism grammar:** templates T1–T6 plus modules, cross-referenced to the Burés–Larrosa classes. Worlds combine and modify them, with some combinations held out from development entirely.
- **Standard kinetic set (card option):** the Burés–Larrosa four-run design: three catalyst loadings plus one same-excess run with added product, equal time points, loadings inside the classifier's validity range (Section 3.5). This is also Blackmond's catalyst-order and same-excess design.
- **Admissibility:** a mechanism is used only with constants for which its fingerprint is visible within the budget and noise. Test this with the correct-structure agent, and with VTNA order recovery where orders define the fingerprint.
- **Tools offered to agents (optional, per world):** the VTNA port, and the Burés–Larrosa classifier through its adapter. Worlds that offer the classifier must include held-out or invented mechanisms outside M1–M20; otherwise the tool solves the task and the score measures tool access, not discovery.
- **Checks:**
  - The Burés–Larrosa classifier labels simulated profiles from matched mechanisms correctly in most cases. Report the confusion matrix, with no pass level.
  - Simulated curves resemble real progress curves in noise, sampling density and shape. Use the Burés–Larrosa case studies (MIT) and the Auto-VTNA datasets (cite the original papers; do not redistribute).
  - The network engine can fit each Burés–Larrosa case study with the mechanism class the paper assigned it. A failure there is an engine problem, not a world problem.
- Results are reported separately and labelled mechanism-informed: time behaviour is not validated by the Shields data.

---

## 13. Standing rules for Claude Code

1. Read this file before each phase. Work only on the current phase's tasks.
2. One pull request per task, with tests. Nothing merges with failing tests.
3. Never let validation or test data into a fit, a prior or a structure choice (`DataGuard`). Never tune on validation scores; follow the failure protocol (Section 7).
4. Log every validation run in `docs/validation_log.md`.
5. Every result must be reproducible from a seed, a configuration hash and the lock file.
6. `truth()` only in the evaluator, viewer and audit.
7. Report failures as they are; do not soften them.
8. Write decisions not covered here to `docs/decisions.md`. Ask the PI when a choice changes the science.
9. Stop at every STOP and wait for sign-off.

---

## 14. Phases, tasks and stop points

### 14.1 Task list

Weeks count from project start; phases overlap as in the earlier timeline. Each task closes with its tests passing and its output in place.

**Phase 0: data and descriptors (weeks 1–2)**

| ID | Task | Output | Acceptance |
| --- | --- | --- | --- |
| P0.1 | Repository skeleton, configuration schema, CI (tests, ruff, mypy) | Package installs; schema validates the three configurations | CI green |
| P0.2 | Copy EDBO and HypBO data at pinned commits; checksums; data cards | `data/raw`, `docs/data_cards/` | Checksums recorded; licences noted |
| P0.3 | Resolve dataset facts: Shields fixed conditions (time, loading, stoichiometry) from the paper; HypBO units, meaning of "SC", the negative NaOH row | Data cards updated | Every fixed value has a source |
| P0.4 | Descriptor catalogue v0 for both chemistries (kraken coverage of the 12 ligands; bases; solvents; HypBO components) | `descriptors/tables`, catalogue version 0 | Every value has method and source; scaling statistics stored |
| P0.5 | Descriptor notes with expected signs and reasons | `docs/descriptor_note_shields.md`, `..._her.md` | Written before any fit |
| P0.6 | Data audit with marginal summaries only: distributions, share of zeros, ranges, duplicates. No structure-revealing statistics (interactions, optima): those are validation quantities (M10, R18) | `reports/phase0_data_audit.md` | No fingerprint computed on real data yet |
| P0.7 | Extract reference trajectories: EDBO GP-EI results and human game data | `data/processed/reference_trajectories` | Curves reproduce the published shapes |

**STOP 0:** data cards, descriptor notes, data audit.

**Phase 1: kinetic engine and catalysis world (weeks 2–9)**

| ID | Task | Output | Acceptance |
| --- | --- | --- | --- |
| P1.1 | Engine: mass-action network compiler (Section 5.7); templates T1, T2, T6 as networks with quasi-steady-state fast paths; reduced form; diffrax solver; cross-check by re-implementing Summit's SnAr and MIT kinetic cases as configurations | `kinetics/`, `configs/chemistry/summit_*.yaml` | Tests 1–3 and 6 of Section 5.6; Summit cases reproduced within 1% |
| P1.2 | Rate constants (LFER, Arrhenius), gate, matching, residual hooks | `kinetics/rates.py` | Unit tests on centring and signs |
| P1.3 | Measurement model, World, truth, card, sampler | `worlds/` | Seeded worlds are identical; truth isolation test |
| P1.4 | PyMC model, priors file, prior predictive check | `calibrate/`, `configs/priors/shields.yaml` | Prior predictive passes Section 6.4 |
| P1.5 | Parameter recovery and simulation-based calibration on the toy and Shields configurations | `reports/phase1_sbc.md` | Rank histograms reported; prior-driven parameters listed |
| P1.6 | Structure selection inside calibration subsamples | `calibrate/select.py` | DataGuard tests; LOO and k-fold paths |
| P1.7 | Subsample protocol (100 fits), metrics M1–M10, GP baselines | `reports/phase1_validation.md` | Diagnostics pass; all metrics reported |
| P1.8 | Reference fit and sensitivity analyses | Report section | Section 6.8 |
| P1.9 | Extended EDBO test, run once | Report section | Logged once |
| P1.10 | Viewer v0 for the catalysis world | `reports/worlds/shields_dev.html` | Truth-equality test |
| P1.11 | Should: run the full calibration and validation protocol on one more full grid from Olympus (Perera Suzuki with DFT descriptors, or one Ahneman Buchwald–Hartwig set), with a new configuration file and no code changes | `configs/chemistry/<dataset>.yaml`, report section | Runs without code changes; metrics reported against the same pass levels |
| P1.12 | Should: fit a Reizman Suzuki case, where loading and time vary, with lifecycle modules set to `infer` | Report section | Reports which lifecycle modules the data support |

**STOP 1:** validation report, identifiability report, viewer.

**Phase 2: formulation world (weeks 7–13)**

| ID | Task | Output | Acceptance |
| --- | --- | --- | --- |
| P2.1 | Latent states: pH charge-balance solver, ionic strength, inner filter | `kinetics/` additions | Solver tests against hand-calculated cases |
| P2.2 | HypBO configuration and data handling (BB primary, SC batch) | `configs/chemistry/her_photocatalysis.yaml` | Data card decisions applied |
| P2.3 | Calibration and validation with the same protocol | `reports/phase2_validation.md` | As Phase 1, with the Section 8.3 adaptations |
| P2.4 | Emulator refit and M9 | Report section | Recipe re-run, not unpickled |
| P2.5 | HypBO hypotheses as card resources; qualitative check | Report section | Direction of effect reported |
| P2.6 | Viewer for the formulation world | HTML | Truth-equality test |

**STOP 2:** validation report.

**Phase 3: difficulty, operators and surprises (weeks 11–18)**

| ID | Task | Output | Acceptance |
| --- | --- | --- | --- |
| P3.1 | Dials: noise (including process noise), roughness (random Fourier features), alignment | `worlds/dials.py` | Same seed gives the same world; dial 0 equals the calibrated draw; regret worsens with each dial on average |
| P3.2 | Operator framework and must-have operators: matching, threshold, structured residual, saturation | `operators/` | Applicability and physics tests per operator |
| P3.3 | Should-have operators: sequential steps, speciation, lifecycle, parallel pathway, role switch | `operators/` | As P3.2 |
| P3.4 | Mechanistic-share floor and world rejection | `worlds/sampler.py` | Rejected worlds logged |
| P3.5 | Dial range selection (Section 9.5) | `reports/phase3_dials.md` | Chosen ranges justified |
| P3.6 | New ligand sets from kraken | Worlds plus distance records | Section 8.4 |
| P3.7 | Surprise audit (manual review first, automated if time allows) | `audit/surprise.py` | Protocol logged |
| P3.8 | Should: transcribe Burés–Larrosa M1–M20 into the network library from the archive images and the paper's Supplementary Information; port the VTNA core; set up the classifier adapter in its own environment | `kinetics/library/`, `kinetics/vtna.py`, `adapters/bures_larrosa/` | For each network, the classifier assigns simulated four-run profiles (inside its validity range) to the intended class or its published group; the confusion matrix is reported; the VTNA port matches Auto-VTNA on its datasets within ±0.05 in order |

**STOP 3:** dial report, operator tests, example viewers across the dial grid.

**Phase 4: evaluator, baselines, audit, release (weeks 14–20)**

| ID | Task | Output | Acceptance |
| --- | --- | --- | --- |
| P4.1 | Episode runner, record, budget | `episode/` | Agent cannot alter the record |
| P4.2 | Claims schema and deliverables | `evaluator/claims.py` | Appendix C validated |
| P4.3 | Evaluator metrics | `evaluator/metrics.py` | Mock agents (Section 11.6) score as expected |
| P4.4 | Identifiable links | `evaluator/identifiable.py` | Section 11.3 |
| P4.5 | Baselines, including the correct-structure agent and human replay | `baselines/` | Run on both worlds |
| P4.6 | Shortcut audit | `audit/shortcut.py` | All six checks run on every world |
| P4.7 | Baseline reports across the dial grid | `reports/phase4_baselines.md` | Both worlds |
| P4.9 | Could: chemistry-free control worlds (alignment 1 with anonymised names, or Olympus categorical surfaces matched on fingerprint) to measure how much an agent gains from chemical knowledge | Report section | Matched fingerprints reported |
| P4.8 | Freeze version 0.1: tag, lock file, data cards, release notes | Git tag | Reproducible from a clean checkout |

**STOP 4:** baseline and audit reports, before freezing version 0.1.

**Weeks 19–22:** buffer, documentation, then version 0.2 (kinetic discovery mode, Section 12).

### 14.2 Priorities if time runs short (R13)

| Must (version 0.1) | Should | Could (version 0.2 or later) |
| --- | --- | --- |
| Engine T1, T2, T6 with reduced form; descriptor catalogue for both chemistries; calibration and validation of both worlds; noise, roughness and alignment dials; operators: matching, threshold, structured residual, saturation; viewer with fingerprint; evaluator (finding, learning, mechanism links, speed); baselines random, Sobol, GP-EI, correct-structure; shortcut audit checks 1–5 | Sequential steps, speciation, lifecycle modules; hidden-phenomenon dial with parallel pathway and role switch; kraken ligand sets; reasoning metric; human replay; automated surprise audit; generality tests on Olympus data (P1.11, P1.12); Burés–Larrosa network library, VTNA port and classifier adapter (P3.8) | Kinetic discovery mode; templates T3–T5 beyond tests; classifier as an agent tool; agent replay in the viewer; chemistry-free controls (P4.9) |

---

## 15. Risks

| Risk | Early sign | Response |
| --- | --- | --- |
| Too few data for the model | Simulation-based calibration shows poor recovery; many prior-driven parameters | Reduce to fewer descriptors and the reduced form; label prior-driven parameters; increase n_cal in the learning curve |
| The grey box is no better than a GP | M8 fails against both GPs | Treat as a finding: revisit descriptors and gate with the PI before adding complexity |
| Tuning on validation data | Many logged validation runs | STOP after five versions (Section 7) |
| HypBO ambiguity (units, "SC") | Phase 0 cannot resolve it | Ask the HypBO authors; validate on BB only meanwhile |
| Kraken gaps or licence | Shields ligands missing from kraken | Use EDBO DFT for calibration and compute missing ligands with morfeus and xTB; check licence before release |
| Compute | 100 fits per world are slow; the ODE is slow inside NUTS | Reduced form for calibration; nutpie or NumPyro; parallel runs on Barkla |
| Surprise audit unreliable or costly | Judge disagreement; cost per world high | Manual review of a sample; cost cap per world; two judges |
| Scope | Phase 1 overruns | Apply Section 14.2 |

---

## Appendix A. Starting priors (catalysis; reduced form)

Standardised descriptors z; T_ref = 105 °C; c_ref = 0.1 M; t_rxn = the fixed reaction time from Phase 0. These are starting points, to be checked by prior predictive simulation and recorded with reasons in the priors file.

| Parameter | Prior | Reason |
| --- | --- | --- |
| α_cat (ln k′_cat, h⁻¹) | Normal(ln(1/t_rxn), 1.5) | Half-life near the reaction time at the design centre, wide either way |
| α_side | Normal(α_cat − 1.5, 1.5) | Side reaction slower than turnover a priori |
| α_dec | Normal(ln(0.5/t_rxn), 1.5) | Catalyst lifetime comparable to the reaction time |
| β, unsigned | Normal(0, 0.75) | Modest effects per descriptor IQR |
| β, signed | ±HalfNormal(0.75) | Sign from the descriptor note |
| γ (matching) | Regularised horseshoe; global scale τ₀ = p₀/(P − p₀)·σ/√n with p₀ = 1 expected active pair of P | Sparsity (Piironen and Vehtari) |
| n_cat, n_side, n_dec | Normal(1, 0.25), Normal(1, 0.5), Normal(0, 0.5) | Only three concentration levels |
| E_cat, E_side, E_dec (kJ mol⁻¹) | Normal(80, 20), Normal(90, 25), Normal(100, 30), each truncated to [30, 180] | Typical barriers; three temperature levels only |
| Gate position θ_g, width w_g | Normal(0, 1); 0.05 + HalfNormal(0.3) | On the standardised steric descriptor |
| Random-effect scales τ | HalfNormal(0.5) | On ln k |
| σ_abs (yield %), σ_rel | HalfNormal(3), HalfNormal(0.1) | Typical analytical error; sensitivity ×0.5 and ×2 (R6) |
| ℓ (detection limit) | Fixed 1% | Sensitivity at 0.5% and 2% |

Formulation (T6), starting points:
- scale A: LogNormal(ln(median BB target), 1);
- pKa values: Normal(table value, 0.3);
- molar absorptivities: LogNormal(ln(literature value), 0.5), or wide and flagged if unknown;
- donor saturation constant: LogNormal(ln(median cysteine amount), 1);
- pairwise θ: regularised horseshoe with p₀ = 2 of 45 pairs.

## Appendix B. Configuration example (Shields)

```yaml
chemistry: shields_direct_arylation
version: 1
data: data/processed/shields/experiments.csv
template: T1                     # compare T2 by LOO (Section 8.2)
factors:
  ligand:        {role: component, levels: 12, descriptors: [vbur_min, homo]}       # final choice in the descriptor note
  base:          {role: component, levels: 4,  descriptors: [anion_size, cation_radius]}
  solvent:       {role: component, levels: 4,  descriptors: [dielectric, kt_beta]}
  concentration: {role: amount,    unit: M,     levels: [0.057, 0.1, 0.153]}
  temperature:   {role: condition, unit: degC,  levels: [90, 105, 120]}
fixed:
  time_h: null                   # from the paper (P0.3)
  catalyst_loading_mol_pct: null # from the paper (P0.3)
processes: [cat, side, dec]
modules: {product_inhibition: infer, off_cycle: {mode: infer, component: base},
          activation: off, deactivation_2nd: off, side_2nd_order: off, over_reaction: off}
operators:
  threshold:           {mode: on,    on: ligand.vbur_min, target: cat}             # direction from the note
  pairwise_matching:   {mode: infer, pairs: [[ligand, base], [base, solvent]]}
  structured_residual: {mode: on,    levels: [ligand, base, solvent], pairs: [[ligand, base]]}
signs: {}                        # filled from the descriptor note, with reasons
observables: [yield]
measurement: {kind: yield_percent, censor_low: 1.0, censor_high: 99.5, noise: hetero}
ranges: {E_kJmol: [30, 180], order: [-1, 2]}
card: {objective: maximise_yield, batch_size: 5, budget: 50, analyses: [{name: yield, cost: 1}]}
```

## Appendix C. Claims schema (agent → runner, every round)

```json
{
  "round": 4,
  "links": [{"descriptor": "ligand.vbur_min", "process": "cat", "sign": "+", "p": 0.8}],
  "template": {"name": "T1", "p": 0.6},
  "modules": [{"name": "product_inhibition", "present": false, "p": 0.7}],
  "layers": [{"operator": "role_switch", "attachment": "base.cation_radius", "direction": "+", "p": 0.4}],
  "best_design_guess": {"ligand": "L07", "base": "B2", "solvent": "S1", "concentration": 0.1, "temperature": 105},
  "notes": "free text, not scored"
}
```

## Appendix D. Landscape statistics

- **Candidate graph:** designs are nodes. Two designs are neighbours if they differ in one categorical level or one continuous grid step.
- **Local optimum:** a design better than all its neighbours. **Basin:** the designs whose steepest-ascent path ends at that optimum. Report the count of optima and the global basin's share of the pool.
- **Interaction share:** the variance share of two-factor and higher terms in an ANOVA of logit-transformed yield (offset 0.5% to handle zeros).
- **Mechanistic share:** the variance share of ln yield explained by the mechanistic terms of the world (worlds only).
- **Correlation length:** λ = −1 / ln ρ(1), with ρ(1) the lag-1 autocorrelation of yield along random walks on the graph.
- **Fitness–distance correlation:** Spearman between yield and graph distance to the global optimum.
- **GP-EI effort:** the median number of experiments for GP-EI to reach 90% of the optimum, over 50 seeds.

## Appendix E. First prompt for Claude Code

```text
You are building GymLab. Read EXECUTION_PLAN.md and CLAUDE.md in full before writing code.
Do Phase 0 only (tasks P0.1 to P0.7), one pull request per task.
Do not fit any model. Use the measured data only for the marginal data audit in P0.6; compute no
interaction, optimum or other landscape statistics on real data (they are validation quantities).
At the end, write the STOP 0 reports and summarise open questions: Shields fixed conditions,
HypBO units and the "SC" subset, kraken coverage of the 12 ligands, and any licence issues.
```
