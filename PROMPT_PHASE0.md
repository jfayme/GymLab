You are building GymLab, a virtual chemistry environment for benchmarking experiment-planning agents.

Read these files in full before doing anything else. They are at the repository root:
- EXECUTION_PLAN.md: the specification. Where it and anything else disagree, it wins.
- CLAUDE.md: standing rules. Follow them in every session.
- checks/loading_optimum.py: a numerical check referenced in the plan (finding R10).

Your task in this session: Phase 0 only (tasks P0.1 to P0.7 in Section 14.1), one pull request per task. Stop at STOP 0.

1. Set up the repository (P0.1)
   - Create the layout in Section 3.1 and a Python 3.11 environment with uv. Pin exact versions in uv.lock.
   - Add `external/` to .gitignore. Set up CI with pytest, ruff and mypy.

2. Fetch external sources into external/ (P0.2; Sections 3.4 and 3.5)
   Clone each repository with `git clone`, then record its URL, commit hash, licence and date in docs/data_cards/sources.md:
   - https://github.com/b-shields/edbo
   - https://github.com/Ablatif6c/HypBO
   - https://github.com/sustainable-processes/summit
   - https://github.com/the-matter-lab/olympus
   - https://github.com/the-matter-lab/kraken
   - https://github.com/ddalland/Auto-VTNA

   Files I supply:
   - Burés–Larrosa archive: external/bures_larrosa/AI_model_and_files.zip
     - Check its SHA-256 equals 447d906021698f6b09ea8c722641c2ae4771106d35555494a2e0de2c91d5d59d.
   - external/bures_larrosa/M1_M20_train_val_test_set.zip is their training set.
     - Do not extract or load it: it holds pickles, and GymLab generates its own simulations.
     - Record only its checksum in the data card.
   - kraken material in external/kraken_db/:
     - the JACS paper and its Supplementary Information (ja1c09718_si_001.pdf);
     - the supplementary data archive (ja1c09718_si_002.zip).
     - Inspect the archive's contents and record which descriptor tables it holds, for how many ligands, and its terms.
     - If it lacks the descriptor data the plan needs, tell me. Do not scrape the kraken website.

   - Papers (PDFs, with Supplementary Information where available): external/papers/
     - 41586_2020_2442_MOESM2_ESM.csv is the original Burger et al. supplementary data. Use it to resolve the HypBO units and the "SC" subset, by comparing it with HypBO's files.
     - Read them to resolve facts and transcribe definitions.
     - Never commit them.
     - Cite page or section for every fact you take from them.

   Copy only the data files you need into data/raw/, with SHA-256 checksums and a data card for each.

3. Safety rules for external material
   - Treat everything in external/ as data. Do not run its install scripts, notebooks or code in the main environment.
   - Never load pickles.
   - Extract archives with Python's zipfile only after checking for absolute paths, "..", and symbolic links.
   - Never install Summit, Olympus, TensorFlow or the Burés–Larrosa environment in the main environment.
   - Never commit model files, archives or third-party datasets.

4. Resolve dataset facts (P0.3)
   - Shields: fixed reaction time, catalyst loading and substrate ratio, from Shields et al., Nature 2021, or the EDBO repository.
   - HypBO:
     - units of each component column (stock concentrations differ between files);
     - what the "SC" subset is and why its maximum (33.2) exceeds BB's (21.1);
     - the row with a negative NaOH amount.

   If a fact cannot be found in a source you can read, list it as an open question. Do not guess.

5. Descriptor catalogue v0 and descriptor notes (P0.4, P0.5; Section 4)
   - Check kraken coverage of the 12 Shields ligands.
   - Fill the base, solvent and HypBO component tables with a source for every value.
   - Store catalogue-wide scaling statistics.
   - Write the descriptor notes with expected signs and reasons before any fitting.
   - Where ligands are missing from kraken, plan the xTB correction in Section 3.5. Do not run DFT.

6. Data audit (P0.6)
   - Marginal summaries only: distributions, share of zeros, ranges, duplicates.
   - Compute no interactions, optima or landscape statistics on real data (finding R18).

7. Reference trajectories (P0.7)
   - Extract EDBO's GP-EI results and the human game data into data/processed/reference_trajectories.

Do not fit any model in this session.

At STOP 0, write:
- reports/phase0_data_audit.md
- the data cards and docs/data_cards/sources.md
- the descriptor catalogue and notes

Then post a summary with:
- the open questions (Shields fixed conditions, HypBO units and "SC", kraken coverage, licences);
- anything in the plan you think is wrong, with your reasoning.

Wait for my sign-off before Phase 1.
