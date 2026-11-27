# The GymLab website

A public site, deployed on Railway from this repository (D-046).

| Page | What |
| --- | --- |
| `/` | Overview in the style of the project figure: build worlds, play, score; live Phase 1 status |
| `/reports`, `/decisions`, `/validation-log`, `/guide` | The repository's reports and records, rendered |
| `/results` | Validation metrics per subsample, learning curve, SBC rank histograms (from `reports/data/`) |
| `/worlds` | The 3D world explorer: any seed below 1,000,000 opens a core world (episodes use the seeds above), any two factors as axes, the rest held fixed, all five dials and what-if parameters with Compute, below the landscape the core world against the real Shields grid, a ligand picker that swaps any ligand for one of kraken's 1,558 phosphines, and a substrate dial with analogue substrates whose effects are invented (D-065, D-066, D-069, D-070, D-072) |
| `/play` | Play a hidden world in the browser |
| `/api` | The agent API (JSON): create an episode, submit rounds with claims, finish and score |

## Deploy on Railway (once)

Follow the step-by-step guide, [docs/deploy_railway.md](deploy_railway.md). In short: create a project from the GitHub repository `jfayme/GymLab`; Railway builds the `Dockerfile`. Set the health check `/health` in the service settings. `railway.json` is no longer read by Railway and was removed (D-062). Add a volume at `/app/data`, and generate a domain. No variables are required.

Public worlds use synthetic descriptor tables (`GYMLAB_SYNTHETIC_DESCRIPTORS=1`, set by the `Dockerfile`), because the kraken-derived phosphine table is never committed (D-021, D-062).

## Update what the site shows

Results come from committed files, so after new runs:

```bash
uv run python -m gymlab.web.export_results      # reports/data/*.json from data/processed
uv run python -m gymlab.validate.stop1           # reports/stop1_summary.md (status table)
git add reports && git commit && git push        # Railway redeploys
```

## Run it locally

```bash
uv sync --group web
uv run flask --app "gymlab.web.app:create_app()" run    # http://localhost:5000
```
