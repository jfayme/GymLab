# GymLab: rules for Claude Code

GymLab is a virtual chemistry environment for benchmarking experiment-planning agents. Hidden "worlds" are kinetic catalytic-cycle models calibrated on real data, then made harder with dials and invented mechanistic layers. The full specification is `EXECUTION_PLAN.md`. Read it before starting any phase.

## Always

- Work only on the current phase's tasks (EXECUTION_PLAN.md, Section 14). One pull request per task, with tests.
- Stop at every **STOP**: write the named report to `reports/`, summarise it in the pull request, and wait for the PI's sign-off.
- Seed every source of randomness. A world is identified by (configuration hash, posterior draw, dial settings, layer specs, seed).
- Use float64 in JAX. Use the reduced kinetic form when the module set allows; test it against the ODE.
- Log every validation run in `docs/validation_log.md`. Record any decision this file and the plan do not cover in `docs/decisions.md`.
- Write documentation and reports in British English.
- Resolve facts and transcribe definitions from the papers in `external/papers/` (PDFs, with Supplementary Information where available). Cite the page or section for every fact you take from them.

## Never

- Never let validation or test rows into a fit, a prior, a descriptor choice or a structure choice. All fitting goes through `DataGuard`.
- Never tune a model on validation scores. Follow the failure protocol (plan, Section 7); stop after five validation versions without a pass.
- Never compute interactions, optima or other landscape statistics on real data before Phase 1 validation.
- Never call `truth()` outside `evaluator/`, `viz/` and `audit/`.
- Never unpickle third-party models; refit them from their recipes in the pinned environment.
- Never upgrade dependencies inside a phase.
- Never install Summit or Olympus in the main environment (old pinned dependencies): copy their data with checksums, and run Summit strategies only through the adapter in a separate environment.
- Never load pickles from external sources (pickles execute code). Never import code from `external/`; port it into `gymlab/` with attribution where the licence allows (Section 3.5 of the plan).
- Run the Burés–Larrosa classifier only in its own environment (its `environment.yml`: Python 3.7, TensorFlow 2.1) through `adapters/bures_larrosa/`. Do not retrain it.
- Never commit large binaries (model `.h5` files, archives), third-party datasets or papers to the repository: keep them in git-ignored `external/` with checksums in the data cards.
- Never soften or hide a failed result.

## Key facts

- Catalysis validation data: Shields et al. direct arylation, 12 ligands × 4 bases × 4 solvents × 3 concentrations × 3 temperatures = 1,728 yields (494 zeros). Extended set: 2 new ligands, 256 runs, used once as the final test.
- Formulation validation data: HypBO packaging of Burger et al., 1,109 formulations (677 "BB", 432 "SC"). Validate primarily on BB.
- The catalysis card reports yield only.
- The kinetic engine compiles mass-action networks; templates and the Burés–Larrosa mechanisms M1–M20 are networks in `kinetics/library/`.
- Descriptors come from the universal catalogue, standardised with catalogue-wide median and IQR.
