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

## Windows note

Smart App Control blocks some unsigned native libraries. `uv run python checks/native_imports.py rdkit` reports any that are blocked (docs/decisions.md, D-016).
