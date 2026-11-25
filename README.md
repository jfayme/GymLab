# GymLab

A virtual chemistry environment for benchmarking experiment-planning agents. Hidden worlds are kinetic catalytic-cycle models calibrated on real data, then made harder with dials and invented mechanistic layers.

- Specification: [EXECUTION_PLAN.md](EXECUTION_PLAN.md)
- Standing rules: [CLAUDE.md](CLAUDE.md)
- Decisions not covered by the plan: [docs/decisions.md](docs/decisions.md)

## Setup

```sh
uv sync --locked          # Python 3.11, exact versions from uv.lock
uv run pytest             # tests
uv run ruff check . && uv run mypy
uv run gymlab validate-config configs/chemistry/*.yaml
```

## Data

Third-party data are never committed. Clone the sources into the git-ignored `external/` folder at the commits in [docs/data_cards/sources.md](docs/data_cards/sources.md) (with `git -c core.autocrlf=false clone`), add the PI-supplied files, then rebuild `data/raw/`:

```sh
uv run python -m gymlab.data.raw sync     # copies and checks every file against data/raw/MANIFEST.sha256
```

## Computed ligand descriptors (MLIP)

Phosphines outside kraken get their steric descriptors from an MLIP conformer search (MACE-POLAR-1-L on the GPU, settings in `configs/descriptors/conformer_search.yaml`), computed the way kraken computes them, then corrected to kraken. The pipeline is ported from bo_attention_smc and cage_prediction (docs/decisions.md, D-028). Model weights are checked against the release's SHA-256 before loading (D-030).

```sh
uv run python -m gymlab.descriptors.mlip_correction --n 32   # calibrate against kraken
```

## Windows note

Smart App Control blocks some unsigned native libraries. `uv run python checks/native_imports.py rdkit` reports any that are blocked (docs/decisions.md, D-016).
