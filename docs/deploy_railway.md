# Deploying the GymLab website on Railway

A step-by-step guide for the first deployment, then for everyday use. It takes about 20 minutes, most of it waiting for the first build. The site is fully public (D-046), and Railway rebuilds it from GitHub on every push to `main`.

Checked on 27 November 2026 against Railway's documentation and by a rehearsal of the image on this laptop (Docker is not installed here). The rehearsal used the committed files minus `.dockerignore` and only `requirements-web.txt`, as the image has. All 27 pages answered, and an episode was created, played and scored. Railway changes its interface from time to time: if a label below differs, look for the nearest equivalent.

## What you need

- A Railway account at [railway.com](https://railway.com), signed in with GitHub (or with GitHub linked to it).
- Access to the repository `jfayme/GymLab`. Railway reads it through its GitHub app, whether the repository is public or private.
- No secrets and no variables. Everything the site needs is in the repository and the `Dockerfile`.
- A plan. The Free plan is "for small apps that can sleep when idle", so the site would be slow on its first visit after a quiet spell. The Hobby plan ($5 a month, with $5 of usage included) keeps it running. Prices are from Railway's pricing page on 27 November 2026.

## Step 1. Create the project from GitHub

1. In the Railway dashboard, click **New Project**, then choose **GitHub repo**.
2. If Railway asks to connect GitHub, accept. On GitHub's screen, choose **Only select repositories**, pick **GymLab**, and install.
3. Back in Railway, search for `GymLab`, click it, and choose **Deploy Now**.
4. Railway finds the `Dockerfile` at the root of the repository and builds it. The build log says **Using detected Dockerfile!**. The first build takes a few minutes, mostly installing JAX. Later builds reuse the cached layers.

What the build does, for reference:
- installs the pinned web dependencies;
- downloads three.js for the world viewer and checks it against a fixed SHA-256;
- copies the repository;
- starts gunicorn on the port Railway provides (`PORT`).

## Step 2. Set the health check (service → **Settings**)

Click the service on the project canvas, then **Settings**:

1. **Healthcheck path:** `/health`. The site answers `ok` there. Railway then switches traffic to a new deployment only once it answers, and marks a deployment that never answers as failed. The default timeout of 300 seconds is ample.
2. **Restart policy:** check that it reads **On Failure**.
3. **Source / branch:** check that the trigger branch is **main**.
4. Optional: if a **Wait for CI** toggle appears, turn it on. Railway then deploys a commit only after the repository's GitHub checks pass. Use it only if the checks are green on `main` (GitHub → **Actions**). Otherwise every deployment is skipped.

Why this is in the dashboard, not in a file: the repository used to carry `railway.json` with these settings. Railway has deprecated that format ("Config as Code"): new services cannot use it, and existing files stop being read on 1 December 2026. The file was therefore removed (D-062).

## Step 3. Add a volume, so episodes survive redeploys (recommended)

Without a volume the site still works, but every deployment, that is every push to `main`, erases the played episodes and the cached viewer pages.

1. Right-click an empty part of the project canvas, or open the command palette (**Ctrl+K**, **⌘K** on a Mac), and choose to add a **Volume**.
2. Connect it to the GymLab service.
3. Set the mount path to **`/app/data`** exactly. The site keeps its SQLite episode store (`episodes.db`) and its viewer cache there.

With a volume attached, each redeploy has a short downtime. Railway stops the old deployment before it mounts the volume on the new one, so that two copies never write to the same database.

## Step 4. Give the site a public address

1. In the service's **Settings**, find **Networking → Public Networking**, and click **Generate Domain**.
2. If Railway asks which port to send traffic to, choose the port it suggests. That port appears in the deploy log line `Listening at: http://0.0.0.0:<port>`, and the site listens on whatever port Railway gives it.
3. You get an `https://` address on a `railway.app` domain, with its certificate handled by Railway. A custom domain can be added in the same place later.

## Step 5. Check that it works (2 minutes)

Open the new address and go through this list:

| Page | What you should see |
| --- | --- |
| `/health` | the word `ok` |
| `/` | the overview, with the Phase 1 status |
| `/reports`, `/decisions`, `/validation-log`, `/guide` | the repository's records, rendered |
| `/results` | the validation and SBC charts |
| `/worlds` | the 3D explorer on world 1, with the core world's table below it. A new seed takes a few seconds to build; after that it is instant, cached on the volume. |
| `/play` → **Start an episode** | the experiment card. Submit one round, then **Finish**: a score appears. |
| `/api` | the agent API description |

Until you complete Step 6, the Worlds and Play pages carry a note saying the descriptors are synthetic. This is expected: the real phosphine table is not in the image (D-021, D-062).

## Step 6. Install the real ligand descriptors (once, 5 minutes)

The phosphine descriptors come from kraken (Gensch et al., *J. Am. Chem. Soc.* 2022). You decided they may be used on the public site (D-069), but the table must never be committed, so it cannot travel with the code. Instead you send it once from your computer to the site's volume (Step 3), where it stays across redeploys. The site accepts only the exact table whose checksum is pinned in the code, so nothing else can be installed this way (D-070).

1. **Make a token.** In PowerShell, in the GymLab folder:
   ```powershell
   uv run python -c "import secrets; print(secrets.token_urlsafe(32))"
   ```
   Copy the line it prints. Treat it like a password.
2. **Give it to the site.** In Railway, open the service → **Variables** → **New Variable**: name `GYMLAB_ADMIN_TOKEN`, value the token. Railway redeploys by itself; wait until the deployment is **Active**.
3. **Send the table.** Back in PowerShell, in the GymLab folder (replace the address with yours):
   ```powershell
   $env:GYMLAB_ADMIN_TOKEN = "<the token>"
   uv run python -m gymlab.web.upload_phosphines https://gymlab.up.railway.app
   ```
   It answers `201 {"descriptors":"real","installed":"phosphines_v0.csv"}`.
4. **Check.** Open `/worlds`: the synthetic note is gone, and the **Ligands** section shows the map of kraken's 1,558 phosphines. Episodes started before the upload keep the synthetic descriptors they began with; new ones use the real ones.
5. **Optional: switch the door off.** Delete the `GYMLAB_ADMIN_TOKEN` variable. The upload address then answers "not found". The table stays on the volume.

If you rebuild the table one day (`python -m gymlab.descriptors.build`) and it changes, the pinned checksum in `gymlab/descriptors/lookup.py` must change with it, in a commit, before the site accepts it.

## Everyday use

- **Every push to `main` redeploys the site.** Claude Code commits to `main` often, so the site follows the repository within minutes. Builds are free. With a volume, each redeploy has a short downtime.
- **To refresh the results the site shows** after new runs, update the committed summaries:

  ```bash
  uv run python -m gymlab.web.export_results      # reports/data/*.json from data/processed
  uv run python -m gymlab.validate.stop1           # reports/stop1_summary.md (status table)
  git add reports && git commit && git push        # Railway redeploys
  ```

- **To pause the site**, open the service's **Settings** and remove the domain, or stop the deployment. To stop redeploys for a while, turn off automatic deploys for the branch.
- **Usage and cost:** see the project's **Usage** page after a day.

## If something goes wrong

| Symptom | Likely cause | What to do |
| --- | --- | --- |
| The build fails with `three.js checksum` | The CDN's three.js file changed | Tell Claude Code. Do not remove the check: it guards what the viewer runs. |
| **Healthcheck failed**, deployment marked failed | The app did not start | Open the deployment's **Deploy Logs** and look for a `Traceback`; send it to Claude Code. |
| The address shows "Application failed to respond" | The domain points at the wrong port | In **Networking**, set the domain's port to the one in the log line `Listening at: …`. |
| Worlds or Play give an error 500, and the log mentions `phosphines_v0.csv missing` | The descriptor switch is overridden | The `Dockerfile` sets `GYMLAB_SYNTHETIC_DESCRIPTORS=auto`. Check that no service variable overrides it. |
| The upload answers `404` | No token on the site | Step 6.2: add `GYMLAB_ADMIN_TOKEN` and wait for the redeploy. |
| The upload answers `403` | The token differs | Copy it again from Railway's variables, with no spaces. |
| The upload answers `400` (SHA-256 differs) | Your local table is not the pinned one | Rebuild it with `uv run python -m gymlab.descriptors.build`, or check the pinned checksum. |
| Episodes disappear after a push | No volume, or a different mount path | Attach a volume at `/app/data` (Step 3). |
| "429 Too Many Requests" | The site's own limits per address (30 new episodes, 900 rounds and 60 viewer builds an hour) | Expected protection; wait an hour or ask Claude Code to change `LIMITS` in `gymlab/web/app.py`. |

## Run the site locally (optional)

```bash
uv sync --group web
uv run flask --app "gymlab.web.app:create_app()" run    # http://localhost:5000
```

Locally the real descriptor catalogue is used if `data/processed/descriptors/` exists. To see the public site before Step 6, set `GYMLAB_SYNTHETIC_DESCRIPTORS=1` first.
