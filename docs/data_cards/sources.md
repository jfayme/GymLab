# External sources

Retrieved on 25 November 2026 (P0.2). Everything lives in the git-ignored `external/` folder and is read-only. The clones were checked out with `core.autocrlf=false`, so their files are byte-identical to the upstream commits (the default Windows setting had converted line endings and changed checksums). `gymlab.data.raw` refuses to copy a file whose working-tree bytes differ from the committed blob.

## Repositories (cloned with `git clone`)

| Source | URL | Commit | Commit date | Licence | Needed for | Copied to `data/raw/` |
| --- | --- | --- | --- | --- | --- | --- |
| EDBO | https://github.com/b-shields/edbo | `9b41eac3f6d9e520547702fd5b0c7ef6441625a4` | 2021-01-15 | MIT, © 2020 Benjamin J. Shields (`LICENSE`, identical to `LICENSE.txt`) | Shields data and DFT descriptors, extended set, GP-EI and human-game trajectories | Yes: [shields](shields.md), [shields_extended](shields_extended.md), [shields_reference](shields_reference.md) |
| HypBO | https://github.com/Ablatif6c/HypBO | `c3293fe8041c6d312e2476a6a93d0465f5f79981` | 2024-12-11 | MIT, © 2024 Abdoulatif Cisse | Formulation data, emulator recipe, expert hypotheses | Yes: [hypbo_her](hypbo_her.md) |
| Summit | https://github.com/sustainable-processes/summit | `1de682d05e97adcfb96cd8376e876cef2d6160d3` | 2024-07-27 | MIT, © 2020 Kobi Felton, Jan Rittig, Alexei Lapkin | Engine cross-checks (P1.1); optional baselines (Phase 4) | No (not needed in Phase 0) |
| Olympus | https://github.com/the-matter-lab/olympus | `440b6b58ebfcaa2391cff7e94b570fb4fda98d68` | 2023-08-13 | MIT, © 2020 Aspuru-Guzik group | Extra full grids (P1.11, P1.12); control surfaces (P4.9) | No (not needed in Phase 0) |
| kraken (code) | https://github.com/the-matter-lab/kraken | `4eaad505c1343e6083032b4a3fda47e004e19734` | 2022-01-11 | MIT, © 2022 Aspuru-Guzik group | Workflow reference (xTB conformer search, DFT selection) | No (code only) |
| Auto-VTNA | https://github.com/ddalland/Auto-VTNA | `4acdbd53bc38f33e2ba2fa8f50a7ba3fad93c88d` | 2026-03-18 | MIT text in `auto_vtna_master/LICENCE.md` (also in each versioned folder), **but the copyright line is the unfilled template "Copyright (c) [year] [copyright holders]"**; no top-level licence file | VTNA port tests (Phase 1/3); kinetic datasets (version 0.2) | No (not needed in Phase 0) |

### Added on 26 November 2026 (D-047, D-049)

Read-only references for the activity-cliff screen and the low-data checks. Nothing is copied to `data/raw/` and no code is imported. Unlike the P0.2 clones, these four were checked out with the default Windows line-ending setting. Their working files may therefore differ in bytes from the upstream blobs, which does not matter because no file is copied from them.

| Source | URL | Commit | Commit date | Licence | Used for |
| --- | --- | --- | --- | --- | --- |
| Sigman threshold tool | https://github.com/SigmanGroup/threshold | `5bc6d2b` | 2021-12-06 | MIT | Split rule of the activity-cliff screen (`calibrate/threshold_screen.py`, rewritten with attribution) |
| CopperMap | https://github.com/SigmanGroup/CopperMap | `3e3cfcb` | 2023-12-18 | MIT | Reading only. Loads pickled models (`imports/`), so it is never run |
| Ullmann project | https://github.com/SigmanGroup/ullmann_project | `516d821` | 2023-12-16 | **None stated**: read only, nothing ported | Multi-threshold decision tree (why gates multiply, D-047) |
| ROBERT | https://github.com/jvalegre/robert | `2426405` | 2026-11-12 | MIT | Version 2 proposals: falsification controls, top-fold extrapolation, leverage domain (D-049) |

## Files supplied by the PI

| File in `external/` | SHA-256 | What it is | Notes |
| --- | --- | --- | --- |
| `bures_larrosa/AI_model_and_files.zip` | `447d906021698f6b09ea8c722641c2ae4771106d35555494a2e0de2c91d5d59d` | Burés–Larrosa classifier package (https://doi.org/10.48420/16965271) | **Matches the expected checksum.** Card: [bures_larrosa](bures_larrosa.md) |
| `bures_larrosa/M1_M20_train_val_test_set.zip` | `dc883ef8decaead09d086fade1a65edb5d4616c9131854e5643750786e3b12ba` | Their training set, 7.08 GB (the README cites https://doi.org/10.48420/16965292) | Checksum only: not extracted, listed or loaded (it holds pickles; GymLab generates its own simulations) |
| `kraken_db/ja1c09718_si_002.zip` | `a99f7c2d95c04f9b3dd0e69dbb1abe7d4da0d8b435e0ee55e2c3baf521555ebf` | kraken Supporting Information data archive | Card: [kraken](kraken.md) |
| `kraken_db/ja1c09718_si_001.pdf` | `c039f17152635bd750b44162982983c57eff0dcc943469af272eb27bb7f4e58c` | kraken Supporting Information (67 pages) | Paper; not committed |
| `kraken_db/kraken paper.pdf` | `e69c16d697e603222a08838cdf39f4ef88bd5a48b843b761184aee4eddee3719` | Gensch et al., *J. Am. Chem. Soc.* 2022, 144, 1205–1217 | Paper; not committed |
| `papers/41586_2020_2442_MOESM2_ESM.csv` | `0beeaa80b1dbc369377d99b46858ffb835fdb540d7dd4c32e5bd6b2059b4215b` | Burger et al. 2020, Supplementary Data | Card: [burger2020](burger2020.md) |

## Papers (`external/papers/`, never committed)

Citation convention for every data card: "PDF p. N" is the page number within the PDF file listed here, which may differ from the journal page; "SI p. N" uses the page number printed on Supporting Information pages.

| File | SHA-256 | Reference (from the paper's first page) |
| --- | --- | --- |
| `Nature Shield 2021.pdf` | `007c91498f3c3ed24b1b3d15c1fef8ec66a469d01ff7100e4c0775134d5dec9d` | Shields, B. J. et al. Bayesian reaction optimization as a tool for chemical synthesis. *Nature* **590**, 89–96 (2021). https://doi.org/10.1038/s41586-021-03213-y |
| `Nature Shield 2021 supplemental.pdf` | `4baad2ca8692b0f13f519f048bb3c66e2b03e32e6fd147823f7297320fdffcc0` | Supplementary Information to the above (127 pages) |
| `Burgner Nature 2020.pdf` | `a7dfecdeb9319dc0713e219ece87af7bfa2550f70573a0bffd82b1889b71520c` | Burger, B. et al. A mobile robotic chemist. *Nature* **583**, 237–241 (2020). https://doi.org/10.1038/s41586-020-2442-2 |
| `Burgner Supplementat.pdf` | `8b4ea7b43de828bba136a4f71e87937554debe0602a3d646cbb72d8e8ef93a89` | Supplementary Information to the above (31 pages) |
| `Hypbo.pdf` | `e5bcb048cb3e4e96aab16067d30b185cd50652ce089389ec206721dd70dd176b` | Cissé, A., Evangelopoulos, X., Carruthers, S., Gusev, V. V. & Cooper, A. I. HypBO: Accelerating Black-Box Scientific Experiments Using Experts' Hypotheses. *Proc. IJCAI-24* (2024) |
| `Chemistry Methods - 2021 - Felton - Summit ….pdf` | `d4c4016d2141395bc617e9b5183d201fe4a97ea211ebae564d8d20160530488b` | Felton, K. C., Rittig, J. G. & Lapkin, A. A. Summit: Benchmarking Machine Learning Methods for Reaction Optimisation. *Chemistry–Methods* **1**, 116–122 (2021). https://doi.org/10.1002/cmtd.202000051 |
| `../hammet/hammet.pdf` (in `external/hammet/`) | `275d166f24a37597c3098e80c56d529c1eb42f4e5ca3ee762bd931cce0984777` | Hansch, C., Leo, A. & Taft, R. W. A Survey of Hammett Substituent Constants and Resonance and Field Parameters. *Chem. Rev.* **91**, 165–195 (1991). Source of the substrate dial's Hammett constants (Table I; D-088) |
| `olympus.pdf` | `b50c00133dff146c578245b22ebda3d44e2a8ef9be909e8ae5fb5ca27e01bc31` | Häse, F., Aldeghi, M., Hickman, R. J. et al. Olympus: a benchmarking framework for noisy optimization and experiment planning. arXiv:2010.04153v2 (30 March 2021) |

## Licences and terms: summary

- The code repositories are all MIT. Auto-VTNA's licence file is an unfilled template; ask the authors to confirm before porting its VTNA core (P3.8).
- **Data terms are not the same as the repositories' code licences.**
  - The Shields data sit in the MIT-licensed EDBO repository, which the paper names as the home of the processed reaction data (Shields et al., Methods, "Data availability", PDF p. 10).
  - The Burger et al. Supplementary Data and the kraken SI archive carry no licence statement that I could find in the paper, the SI or the files. The kraken paper is © ACS. The Burger and Shields papers are "© The Author(s), under exclusive licence to Springer Nature Limited".
- GymLab redistributes none of these data (D-002), so Phase 0 is unaffected. Releasing worlds built on kraken descriptor values needs the terms confirmed (plan, Sections 3.4 and 4.4).
