# Data card: Burés–Larrosa kinetic classifier package

**Use:** mechanisms M1–M20 to transcribe into the network library; the classifier, run only in its own environment through `adapters/bures_larrosa/`; real progress curves (P3.8, version 0.2). Nothing from it is used in Phase 0.

**Source:** supplied by the PI.

| File in `external/bures_larrosa/` | SHA-256 | Status |
| --- | --- | --- |
| `AI_model_and_files.zip` (57.5 MB) | `447d906021698f6b09ea8c722641c2ae4771106d35555494a2e0de2c91d5d59d` | **Matches the expected checksum.** Contents listed with `gymlab.data.archive` (all entries safe); not extracted |
| `M1_M20_train_val_test_set.zip` (7.08 GB) | `dc883ef8decaead09d086fade1a65edb5d4616c9131854e5643750786e3b12ba` | Checksum only. Not extracted, listed or loaded: it holds pickles, and GymLab generates its own simulations |

**Licence:** MIT, © 2022 Jordi Bures, Igor Larrosa (`LICENSE` in the archive). The package DOI is https://doi.org/10.48420/16965271; the README cites https://doi.org/10.48420/16965292 for the training set.

## Archive contents (48 entries, 63.1 MB uncompressed)

- `README`, `LICENSE`, `environment.yml` (conda; Python 3.7, TensorFlow 2.1).
- Scripts: `predict.py`, `train.py`, `utils.py`. **The README also lists `predict_reduced.py`, which is not in the archive.**
- `Data/`: 7 trained Keras models (`M1_20_model*.h5`, about 7–12 MB each), plus input templates `kinetics*.xlsx` and examples `kinetics*.txt`.
- `Images/`: `M1.jpg` to `M20.jpg`, the mechanism diagrams to transcribe.
- `experiments/`: 7 case-study progress curves (`Kinetic_data_Case_study_1` to `_5`, `_6_Me`, `_6_Ph`).

The README's validity ranges for the models (catalyst loadings 1–10 mol% for the full model, 0.1–1 or 0.1–5 mol% for reduced ones; profiles up to 95% conversion or 95% of equilibrium) agree with the plan's Section 3.5.
