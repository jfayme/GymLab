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

**D-011. xtb-python is not installed in the main environment.** `xtb-python` is not on PyPI; the PyPI packages `xtb` (22.1) and `tblite` (0.8.0) offer no Windows wheel and would need a Fortran toolchain to build (checked 25 Nov 2026 with `uv pip install --dry-run --only-binary :all:`). Phase 0 runs no xTB (the correction is planned, not run). The route for xTB (xtb-python on Linux or Barkla, or the xtb binary driven through morfeus) is decided when the correction is run. *Claude Code; to revisit before P3.6.*

**D-012. PyMC's C backend is unavailable on the Windows development machine** (no g++). Phase 1 should sample through nutpie or NumPyro (both run on JAX; nutpie can also use numba), which the plan already allows (Section 6.5). PyTensor warns about this on import. *Claude Code; flagged for Phase 1.*

**D-013. The toy configuration's specifics are synthetic.** Its component descriptors, ranges, fixed values and the one sign prior are design choices for the generality test (Section 8.5), not chemistry claims. *Claude Code.*

**D-014. The formulation world's process names (`quench`, `decay`, `dec`) are provisional.** The plan defines the T6 rate law but not its process list. P2.2 fixes it. *Claude Code.*
