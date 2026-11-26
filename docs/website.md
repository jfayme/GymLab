# The GymLab website

A public site, deployed on Railway from this repository (D-046).

| Page | What |
| --- | --- |
| `/` | Overview in the style of the project figure: build worlds, play, score; live Phase 1 status |
| `/reports`, `/decisions`, `/validation-log`, `/guide` | The repository's reports and records, rendered |
| `/results` | Validation metrics per subsample, learning curve, SBC rank histograms (from `reports/data/`) |
| `/worlds` | Three prior worlds in the 3D viewer |
| `/play` | Play a hidden world in the browser |
| `/api` | The agent API (JSON): create an episode, submit rounds with claims, finish and score |

## Deploy on Railway (once)

1. In Railway, create a project from the GitHub repository `jfayme/GymLab`. Railway reads `railway.json` and builds the `Dockerfile`. Every push to `main` redeploys.
2. Optional: add a volume mounted at `/app/data`, so that episodes survive redeploys. Without one, episodes reset on each deploy.
3. In Settings → Networking, generate a domain. No variables are required.

The health check is `/health`.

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
