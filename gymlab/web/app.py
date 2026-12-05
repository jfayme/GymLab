"""The GymLab website (public): project overview, reports, results, world viewer, play console and
the agent API.

    flask --app "gymlab.web.app:create_app()" run          # local
    gunicorn "gymlab.web.app:create_app()" ...             # Railway (scripts/web_start.sh)

Nothing here fits a model; it serves files from the repository, evaluates worlds drawn from the
priors, and runs episodes. Truth is read only by the evaluator (scores at the end of an episode)
and the viewer (explorer worlds, seeds below runner.MIN_SEED, which episodes never use).
Episode worlds have random seeds kept server-side.
"""

from __future__ import annotations

import ctypes
import gc
import os
import sys
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from flask import Flask, abort, jsonify, redirect, render_template, request, url_for
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.wrappers import Response

from gymlab.episode import runner
from gymlab.web import content

ROOT = Path(__file__).resolve().parents[2]
MAX_CACHED = 1500  # explorer results kept on disk (about 0.25 MB each); the oldest go first


def _trim_memory() -> None:
    """Reclaim Python objects and ask glibc (Linux) to return free heap pages to the OS."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass


def explorer_seed(seed: int) -> bool:
    """Any seed below the episodes' range opens a world in the explorer (D-069): a world anyone
    can view is never one an agent is scored on."""
    return 1 <= seed < runner.MIN_SEED


# (count, seconds); "viewer" counts only worlds not yet computed (each takes about a second)
LIMITS = {"episode": (30, 3600), "round": (900, 3600), "viewer": (150, 3600),
          "admin": (10, 3600)}  # fmt: skip
UPLOAD_MAX = 4 * 1024 * 1024  # the phosphine table is about 0.3 MB


class Limiter:
    """Per-address request counts in memory (one worker process)."""

    def __init__(self) -> None:
        self.hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()

    def allow(self, kind: str, who: str) -> bool:
        limit, window = LIMITS[kind]
        now = time.time()
        with self.lock:
            q = self.hits[(kind, who)]
            while q and q[0] < now - window:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            return True


def create_app(data_dir: str | Path | None = None) -> Flask:
    app = Flask(__name__)
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)  # type: ignore[method-assign]
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
    data = Path(data_dir or os.environ.get("GYMLAB_DATA") or ROOT / "data" / "web")
    store = runner.Store(data / "episodes.db")
    viewer_cache = data / "viewer_cache"
    limiter = Limiter()

    def client() -> str:
        return request.remote_addr or "unknown"

    def cached(path: Path, build: Any) -> Response | tuple[Response, int]:
        """Serve ``path``, building it first (rate-limited) if nobody has computed it yet."""
        import json

        if not path.exists():
            if not limiter.allow("viewer", client()):
                return jsonify(error="too many new worlds from this address; try later"), 429
            data = build()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(data, separators=(",", ":"), default=float),
                           encoding="utf-8")  # fmt: skip
            del data
            try:
                tmp.replace(path)
            except OSError:  # Windows: another request wrote and is serving it; theirs wins
                tmp.unlink(missing_ok=True)
                if not path.exists():
                    raise
            files = sorted(path.parent.glob("*.json"), key=lambda f: f.stat().st_mtime)
            for old in files[: max(0, len(files) - MAX_CACHED)]:
                old.unlink(missing_ok=True)
            _trim_memory()
        resp = Response(path.read_bytes(), mimetype="application/json")
        resp.headers["Cache-Control"] = "public, max-age=3600"
        return resp

    @app.after_request
    def headers(resp: Response) -> Response:
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["Referrer-Policy"] = "same-origin"
        resp.headers["X-Frame-Options"] = "SAMEORIGIN"
        if "Content-Security-Policy" not in resp.headers:
            resp.headers["Content-Security-Policy"] = (
                "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                "script-src 'self'; frame-ancestors 'self'"
            )
        return resp

    @app.context_processor
    def descriptor_mode() -> dict[str, bool]:
        return {"synthetic_descriptors": runner.synthetic_descriptors()}

    @app.get("/health")
    def health() -> tuple[str, int]:
        return "ok", 200

    @app.get("/")
    def home() -> str:
        return render_template("start.html", head=content.headline())

    @app.get("/start")
    def start() -> str:
        """Alias for the landing page so existing /start bookmarks keep working."""
        return render_template("start.html", head=content.headline())

    @app.get("/docs")
    def dev_docs() -> str:
        return render_template(
            "reports.html",
            groups=content.grouped_reports(),
            tasks=content.task_status(),
            has_guide=(ROOT / "docs" / "guide.html").exists(),
        )

    @app.get("/reports")
    def reports() -> str:
        return render_template(
            "reports.html",
            groups=content.grouped_reports(),
            tasks=content.task_status(),
            has_guide=(ROOT / "docs" / "guide.html").exists(),
        )

    @app.get("/reports/<name>")
    def report(name: str) -> str:
        try:
            title, body = content.report(name)
        except (FileNotFoundError, OSError):
            abort(404)
        return render_template("doc.html", title=title, body=body, source=f"reports/{name}.md")

    @app.get("/decisions")
    def decisions() -> str:
        title, body = content.doc("decisions")
        return render_template("doc.html", title=title, body=body, source="docs/decisions.md")

    @app.get("/validation-log")
    def validation_log() -> str:
        title, body = content.doc("validation_log")
        return render_template("doc.html", title=title, body=body, source="docs/validation_log.md")

    @app.get("/guide")
    def guide() -> Response:
        page = ROOT / "docs" / "guide.html"
        if not page.exists():
            abort(404)
        # the guide is the artifact's page (a fragment); the site is dark, so open it in its own
        # dark theme (its CSS defines one under data-theme="dark")
        html = page.read_text(encoding="utf-8")
        back = ('<div style="position:fixed;top:10px;right:14px;z-index:1000;display:flex;gap:8px">'
                '<a href="/docs" style="padding:6px 12px;border-radius:8px;background:#18252c;'
                'color:#e8eef0;font:600 14px system-ui,sans-serif;text-decoration:none;'
                'border:1px solid #354c57">&larr; Dev Docs</a>'
                '<a href="/" style="padding:6px 12px;border-radius:8px;background:#142026;'
                'color:#9eb2b9;font:600 14px system-ui,sans-serif;text-decoration:none;'
                'border:1px solid #354c57">GymLab</a></div>')  # fmt: skip
        if not html.lstrip().lower().startswith("<!doctype"):
            html = (
                '<!doctype html><html lang="en" data-theme="dark"><meta charset="utf-8">'
                + back
                + html
            )  # a way back to the site (D-073)
        resp = Response(html, mimetype="text/html")
        resp.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src https://fonts.gstatic.com; img-src 'self' data:"
        )
        return resp

    @app.get("/results")
    def results() -> str:
        charts = {
            "m1": content.strip_chart("M1_spearman", "Spearman rank agreement (M1)", 0.6),
            "m2": content.strip_chart("M2_top5_recall", "Top-5% recall (M2)", 0.4),
            "m5": content.strip_chart(
                "M5_coverage90", "90% interval coverage (M5)", None, 0.4, band=(0.8, 0.95)
            ),
            "m6": content.strip_chart("M6_deadzone_auc", "Dead-zone AUC (M6)", 0.7, 0.4),
        }
        return render_template(
            "results.html",
            charts=charts,
            curve=content.learning_curve(),
            sbc=content.sbc_grid(),
            nums=content.summary_numbers(),
            head=content.headline(),
            arm_b=content.arm_b_summary(),
        )

    # ---- worlds: one explorer page (D-065) -----------------------------------------------

    @app.get("/worlds")
    def worlds() -> str:
        from gymlab.web import structures
        from gymlab.worlds.dials import KNOWN

        cfg, _ = runner.config_and_pool("shields_direct_arylation")
        seed = request.args.get("world", default=1, type=int)
        initial = seed if explorer_seed(seed) else 1
        return render_template(
            "worlds.html",
            initial=initial,
            live_dials=KNOWN,
            max_seed=runner.MIN_SEED - 1,
            solvents_available=structures.solvents_available(data, cfg),
        )

    @app.get("/worlds/<int:seed>")
    def world_view(seed: int) -> Response:
        """The old one-page-per-world viewer now opens the explorer on that world."""
        if not explorer_seed(seed):
            abort(404)
        return redirect(url_for("worlds", world=seed))

    def ligand_entries(cfg: Any) -> list[str] | None:
        """The explorer's ligand set (?ligands=kraken:1,kraken:2,...; D-070), or None."""
        arg = request.args.get("ligands", "")
        if not arg:
            return None
        if runner.synthetic_descriptors():
            raise ValueError("kraken ligands need the real descriptor table, which this site "
                             "has not installed yet")  # fmt: skip
        from gymlab.worlds.ligands import catalogue, check_entries

        return check_entries(catalogue(cfg), arg.split(","))

    def base_names(cfg: Any) -> list[str] | None:
        """The explorer's base set (?bases=KOAc|RbOAc|...; D-093, D-094), or None."""
        arg = request.args.get("bases", "")
        if not arg:
            return None
        from gymlab.worlds import components as comp

        sep = "|" if "|" in arg else ","
        return comp.check_names(comp.base_catalogue(cfg), arg.split(sep))

    def solvent_names(cfg: Any) -> tuple[list[str] | None, Any]:
        """The explorer's solvent set (?solvents=BuOAc|cyclohexanone; D-093, D-094) and cat."""
        arg = request.args.get("solvents", "")
        if not arg:
            return None, None
        from gymlab.web import structures
        from gymlab.worlds import components as comp

        try:
            cat = structures.solvent_catalogue_from_data(data, cfg)
        except (FileNotFoundError, OSError, ImportError) as e:
            raise ValueError("solvent swaps need the Lapkin table on this server") from e
        # Solvent IUPAC names contain commas (e.g. 1,3,5-trimethylbenzene), so URLs split on '|'
        sep = "|" if "|" in arg else ","
        return comp.check_names(cat, arg.split(sep)), cat

    def explorer_parts(
        seed: int,
        entries: list[str] | None,
        bases: list[str] | None = None,
        solvents: list[str] | None = None,
        solvent_cat: Any = None,
    ) -> tuple[Any, Any, Any]:
        """(configuration, encoder, core parameters) of an explorer world with component swaps."""
        from gymlab.worlds import components as comp
        from gymlab.worlds.ligands import ligand_world
        from gymlab.worlds.sampler import sample_prior_params, shields_encoder

        cfg, _ = runner.config_and_pool("shields_direct_arylation")
        enc = runner.site_encoder(cfg) or shields_encoder(cfg)
        params = sample_prior_params(cfg, enc, seed)
        if entries:
            cfg, enc, params = ligand_world(cfg, enc, params, entries, seed)
        if bases:
            cfg, enc, params = comp.component_world(cfg, enc, params, "base", bases, seed)
        if solvents:
            if solvent_cat is not None:
                cfg, enc, params = comp.component_world(
                    cfg, enc, params, "solvent", solvents, seed, cat=solvent_cat
                )
            else:
                cfg, enc, params = comp.component_world(cfg, enc, params, "solvent", solvents, seed)
        return cfg, enc, params

    def swap_tag(
        entries: list[str] | None,
        bases: list[str] | None = None,
        solvents: list[str] | None = None,
        substrates: dict[str, str | float] | None = None,
    ) -> str:
        import hashlib
        import json

        tag = ""
        if entries:
            tag += "_L" + hashlib.sha256(",".join(entries).encode()).hexdigest()[:16]
        if bases:
            tag += "_B" + hashlib.sha256("|".join(bases).encode()).hexdigest()[:16]
        if solvents:
            tag += "_S" + hashlib.sha256("|".join(solvents).encode()).hexdigest()[:16]
        if substrates:
            raw = json.dumps(substrates, sort_keys=True, separators=(",", ":")).encode()
            tag += "_U" + hashlib.sha256(raw).hexdigest()[:16]
        return tag

    def ligand_info(cfg: Any, entries: list[str] | None) -> list[dict[str, Any]] | None:
        if not entries:
            return None
        from gymlab.worlds.ligands import catalogue

        cat = catalogue(cfg)
        return [{"name": cat.name_of(e), "entry": e, "inside": bool(cat.inside[e])}
                for e in entries]  # fmt: skip

    def base_info(cfg: Any, names: list[str] | None) -> list[dict[str, Any]] | None:
        if not names:
            return None
        from gymlab.worlds import components as comp

        cat = comp.base_catalogue(cfg)
        pka = {str(k): float(v) for k, v in cat.info["pka_water"].astype(float).items()}
        return [
            {
                "name": n,
                "entry": cat.entry_of(n),
                "inside": bool(cat.inside[cat.entry_of(n)]),
                "distance": round(float(cat.distance[cat.entry_of(n)]), 4),
                "pka_water": round(pka[cat.entry_of(n)], 2),
            }
            for n in names
        ]

    def solvent_info(names: list[str] | None, cat: Any) -> list[dict[str, Any]] | None:
        if not names or cat is None:
            return None
        return [
            {
                "name": n,
                "entry": cat.entry_of(n),
                "inside": bool(cat.inside[cat.entry_of(n)]),
                "distance": round(float(cat.distance[cat.entry_of(n)]), 4),
            }
            for n in names
        ]

    @app.get("/api/v1/ligands")
    def ligands() -> Response | tuple[Response, int]:
        """Every kraken phosphine in the model's ligand-descriptor space, for the explorer's
        ligand picker (D-070). Published with the PI's agreement (D-069)."""
        import json

        from gymlab.worlds.ligands import catalogue, catalogue_json

        if runner.synthetic_descriptors():
            return jsonify(error="the kraken descriptor table is not installed on this site",
                           installed=False), 404  # fmt: skip
        cfg, _ = runner.config_and_pool("shields_direct_arylation")
        body = json.dumps(catalogue_json(catalogue(cfg)), separators=(",", ":"))
        resp = Response(body, mimetype="application/json")
        resp.headers["Cache-Control"] = "public, max-age=86400"
        return resp

    @app.post("/admin/phosphines")
    def install_phosphines() -> tuple[Response, int]:
        """Install a kraken-derived phosphine table on the data volume (D-070). Off unless
        GYMLAB_ADMIN_TOKEN is set; accepts only a table whose SHA-256 is pinned in
        descriptors/lookup.py, so even a leaked token cannot install anything else. The hash
        names the catalogue version, and the table goes to that version's path (D-077)."""
        import hmac

        from gymlab.descriptors import lookup

        token = os.environ.get("GYMLAB_ADMIN_TOKEN", "")
        if not token:
            abort(404)
        if not limiter.allow("admin", client()):
            return jsonify(error="too many attempts; try later"), 429
        given = request.headers.get("Authorization", "")
        if not hmac.compare_digest(given.encode(), f"Bearer {token}".encode()):
            return jsonify(error="not authorised"), 403
        request.max_content_length = UPLOAD_MAX
        data = request.get_data(cache=False)
        digest = lookup.table_sha256(data)
        version = next((v for v, h in lookup.PHOSPHINES_SHA256_BY_VERSION.items()
                        if h == digest), None)  # fmt: skip
        if version is None:
            return jsonify(error="not a pinned phosphine table (SHA-256 differs)"), 400
        target = lookup.phosphine_path(version)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".upload")
        tmp.write_bytes(data)
        tmp.replace(target)
        return jsonify(installed=target.name, catalogue=version,
                       descriptors=runner.descriptor_mode()), 201  # fmt: skip

    @app.get("/api/v1/reference/shields")
    def shields_reference() -> Response | tuple[Response, int]:
        """The 1,728 unmodified experimental Shields yields for the side-by-side explorer view."""
        from gymlab.web import reference

        raw = reference.load_reference_bytes(data)
        if raw is None:
            return jsonify(
                installed=False,
                error="the unmodified Shields reference grid is not installed on this server yet",
            ), 404
        resp = Response(raw, mimetype="application/json")
        resp.headers["Cache-Control"] = "public, max-age=86400"
        return resp

    @app.post("/admin/shields-reference")
    def install_shields_reference() -> tuple[Response, int]:
        """Install the pinned unmodified Shields reference grid on the data volume (D-002)."""
        import hmac

        from gymlab.web import reference

        token = os.environ.get("GYMLAB_ADMIN_TOKEN", "")
        if not token:
            abort(404)
        if not limiter.allow("admin", client()):
            return jsonify(error="too many attempts; try later"), 429
        given = request.headers.get("Authorization", "")
        if not hmac.compare_digest(given.encode(), f"Bearer {token}".encode()):
            return jsonify(error="not authorised"), 403
        raw = request.get_data(cache=False)
        if reference.payload_sha256(raw) != reference.SHIELDS_REFERENCE_SHA256:
            return jsonify(error="not the pinned Shields reference grid (SHA-256 differs)"), 400
        target = reference.reference_path(data)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".upload")
        tmp.write_bytes(raw)
        tmp.replace(target)
        return jsonify(installed=target.name, n_experiments=1728), 201

    @app.get("/api/v1/structures/ligands")
    def ligand_structures() -> Response | tuple[Response, int]:
        """2D chemical structure SVGs for the 92 in-domain phosphines (D-021, D-086)."""
        from gymlab.web import structures

        raw = structures.load_ligand_structures_bytes(data)
        if raw is None:
            return jsonify(
                installed=False,
                error="2D ligand structure SVGs are not installed on this server yet",
            ), 404
        resp = Response(raw, mimetype="application/json")
        resp.headers["Cache-Control"] = "public, max-age=86400"
        return resp

    @app.post("/admin/ligand-structures")
    def install_ligand_structures() -> tuple[Response, int]:
        """Install the pinned 92 in-domain ligand SVG bundle on the data volume (D-021)."""
        import hmac

        from gymlab.web import structures

        token = os.environ.get("GYMLAB_ADMIN_TOKEN", "")
        if not token:
            abort(404)
        if not limiter.allow("admin", client()):
            return jsonify(error="too many attempts; try later"), 429
        given = request.headers.get("Authorization", "")
        if not hmac.compare_digest(given.encode(), f"Bearer {token}".encode()):
            return jsonify(error="not authorised"), 403
        request.max_content_length = UPLOAD_MAX
        raw = request.get_data(cache=False)
        if structures.payload_sha256(raw) != structures.LIGAND_STRUCTURES_SHA256:
            return jsonify(error="not the pinned ligand structures bundle (SHA-256 differs)"), 400
        target = structures.ligand_structures_path(data)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".upload")
        tmp.write_bytes(raw)
        tmp.replace(target)
        return jsonify(installed=target.name, n_ligands=92), 201

    @app.get("/api/v1/bases")
    def bases_api() -> Response:
        """All 20 alkali-metal alkanoate bases with descriptors, hull flags & 2D SVGs (D-093)."""
        import json

        from gymlab.web import structures

        cfg, _ = runner.config_and_pool("shields_direct_arylation")
        body = json.dumps(structures.base_catalogue_payload(cfg), separators=(",", ":"))
        resp = Response(body, mimetype="application/json")
        resp.headers["Cache-Control"] = "public, max-age=86400"
        return resp

    @app.get("/api/v1/solvents")
    def solvents_api() -> Response | tuple[Response, int]:
        """The 82 eligible Lapkin solvents with the D-094 pool, descriptors & 2D SVGs."""
        from gymlab.web import structures

        raw = structures.load_solvent_bundle_bytes(data)
        if raw is None:
            return jsonify(
                installed=False,
                error="solvent swaps need the Lapkin table on this server",
            ), 404
        resp = Response(raw, mimetype="application/json")
        resp.headers["Cache-Control"] = "public, max-age=86400"
        return resp

    @app.post("/admin/solvents")
    def install_solvents() -> tuple[Response, int]:
        """Install the pinned 82-solvent Lapkin bundle + 2D SVGs on the data volume (D-093)."""
        import hmac

        from gymlab.web import structures

        token = os.environ.get("GYMLAB_ADMIN_TOKEN", "")
        if not token:
            abort(404)
        if not limiter.allow("admin", client()):
            return jsonify(error="too many attempts; try later"), 429
        given = request.headers.get("Authorization", "")
        if not hmac.compare_digest(given.encode(), f"Bearer {token}".encode()):
            return jsonify(error="not authorised"), 403
        request.max_content_length = UPLOAD_MAX
        raw = request.get_data(cache=False)
        if structures.payload_sha256(raw) != structures.SOLVENT_BUNDLE_SHA256:
            return jsonify(error="not the pinned solvent bundle (SHA-256 differs)"), 400
        target = structures.solvent_bundle_path(data)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".upload")
        tmp.write_bytes(raw)
        tmp.replace(target)
        return jsonify(installed=target.name, n_solvents=82, n_inside=40), 201

    @app.get("/api/v1/worlds/<int:seed>/landscape")
    def world_landscape(seed: int) -> Response | tuple[Response, int]:
        """An explorer world's true yield on a fine grid, with optional dials, component swaps
        (ligands, bases, solvents), and what-if edits (D-066, D-093)."""
        import hashlib
        import json

        from gymlab.viz.landscape import EDIT_TEXT, EDITS, apply_edits, check_edits, landscape
        from gymlab.worlds import substrates as sub_mod
        from gymlab.worlds.dials import KNOWN
        from gymlab.worlds.sampler import make_world, shields_encoder

        if not explorer_seed(seed):
            abort(404)
        cfg, _ = runner.config_and_pool("shields_direct_arylation")
        sub_roles = (
            tuple(sub_mod.spec(cfg.chemistry)["roles"]) if sub_mod.available(cfg.chemistry) else ()
        )
        sub_keys = {f"sub_{r}" for r in sub_roles}
        args = dict(request.args)
        swap_keys = {"ligands", "bases", "solvents", *sub_keys}
        dial_args = {k: v for k, v in args.items() if k in KNOWN}
        edit_args = {k: v for k, v in args.items() if k not in KNOWN and k not in swap_keys}
        raw_subs = {r: args[f"sub_{r}"] for r in sub_roles if f"sub_{r}" in args}
        enc = runner.site_encoder(cfg) or shields_encoder(cfg)
        try:
            entries = ligand_entries(cfg)
            bases = base_names(cfg)
            solvents, solv_cat = solvent_names(cfg)
            dials = runner.check_dials(dial_args or None)
            sub_sel = sub_mod.parse_substrate_selection(cfg.chemistry, raw_subs) if raw_subs else {}
            if sub_sel and "substrate" in dials:
                raise ValueError("pass either substrate or per-family sub_* parameters, not both")
            edits = check_edits(edit_args, tuple(enc.descriptor_names))
        except (runner.EpisodeError, ValueError) as e:
            return jsonify(error=str(e), editable=sorted([*EDITS, *EDIT_TEXT])), 400
        dials = {k: round(round(v / 0.05) * 0.05, 2) for k, v in dials.items()}
        dials = {k: v for k, v in dials.items() if v}
        mode = "_synthetic" if runner.synthetic_descriptors() else ""  # never mix the two (D-062)
        tag = swap_tag(entries, bases, solvents, sub_sel) + "".join(
            f"_{k}{v:.2f}" for k, v in sorted(dials.items())
        )
        if edits:
            key = json.dumps(edits, sort_keys=True).encode()
            tag += "_e" + hashlib.sha256(key).hexdigest()[:16]
        path = viewer_cache / f"landscape_{seed}{mode}{tag}.json"

        def build() -> dict[str, Any]:
            from gymlab.worlds.design import candidate_pool

            wcfg, wenc, params = explorer_parts(seed, entries, bases, solvents, solv_cat)
            edited = apply_edits(params, edits)
            extra_layers: tuple[dict[str, Any], ...] = ()
            if sub_sel:
                pool_enc = wenc.encode(candidate_pool(wcfg))
                edited, sub_layer = sub_mod.apply_substrate_roles(
                    edited, pool_enc, sub_sel, seed, wcfg
                )
                if sub_layer:
                    extra_layers = (sub_layer,)
            world = make_world(
                wcfg, edited, wenc, draw_index=-1, seed=seed, dials=dials, layers=extra_layers
            )
            out: dict[str, Any] = landscape(world)
            out.update(
                seed=seed,
                dials=dials,
                edits=edits,
                ligands=ligand_info(cfg, entries),
                bases=base_info(cfg, bases),
                solvents=solvent_info(solvents, solv_cat),
                synthetic_descriptors=runner.synthetic_descriptors(),
            )
            return out

        return cached(path, build)

    @app.get("/api/v1/worlds/<int:seed>/core")
    def world_core(seed: int) -> Response | tuple[Response, int]:
        """The core world's credentials (viz.core, D-069): the dial-0 world of this seed against
        the real Shields grid, on the statistics M9 and M10 use."""
        from gymlab.viz.core import core_metrics, real_grid
        from gymlab.worlds.design import candidate_pool
        from gymlab.worlds.sampler import make_world

        if not explorer_seed(seed):
            abort(404)
        cfg, _ = runner.config_and_pool("shields_direct_arylation")
        try:
            entries = ligand_entries(cfg)
            bases = base_names(cfg)
            solvents, solv_cat = solvent_names(cfg)
        except ValueError as e:
            return jsonify(error=str(e)), 400
        mode = "_synthetic" if runner.synthetic_descriptors() else ""

        def build() -> dict[str, Any]:
            wcfg, wenc, params = explorer_parts(seed, entries, bases, solvents, solv_cat)
            world = make_world(wcfg, params, wenc, draw_index=-1, seed=seed)
            comps = [f for f, x in wcfg.factors.items() if x.role == "component"]
            conds = [f for f, x in wcfg.factors.items() if x.role != "component"]
            metrics = core_metrics(world, candidate_pool(wcfg), comps, conds)
            return {
                "seed": seed,
                "source": "prior",
                "world": metrics,
                "real": real_grid(),
                "ligands": ligand_info(cfg, entries),
                "bases": base_info(cfg, bases),
                "solvents": solvent_info(solvents, solv_cat),
                "synthetic_descriptors": runner.synthetic_descriptors(),
            }

        tag = swap_tag(entries, bases, solvents)
        return cached(viewer_cache / f"core_{seed}{mode}{tag}.json", build)

    @app.get("/vendor/three.min.js")
    def three_js() -> Response:
        """Three.js r159 (MIT), from the checksummed copy the image downloads (Dockerfile)."""
        from gymlab.viz.build import three_js as read_three

        try:
            text = read_three()
        except (FileNotFoundError, ValueError):
            abort(404)
        resp = Response(text, mimetype="text/javascript")
        resp.headers["Cache-Control"] = "public, max-age=86400"
        return resp

    # ---- play: browser console ----------------------------------------------------------

    @app.get("/play")
    def play() -> str:
        return render_template("play.html", playable=runner.PLAYABLE)

    @app.post("/play/start")
    def play_start() -> Response:
        if not limiter.allow("episode", client()):
            abort(429)
        from gymlab.worlds.dials import KNOWN

        dials = {k: request.form.get(k, "0") for k in KNOWN}
        try:
            ep = store.create(request.form.get("config", runner.PLAYABLE[0]), dials)
        except runner.EpisodeError:
            abort(400)
        return redirect(url_for("episode_page", episode_id=ep.id))

    def load(episode_id: str) -> runner.Episode:
        try:
            return store.load(episode_id)
        except KeyError:
            abort(404)

    @app.get("/play/<episode_id>")
    def episode_page(episode_id: str) -> str:
        from gymlab.web import rivals

        with store.locked(episode_id):
            ep = load(episode_id)
            rstate = rivals.sync_rivals(data, ep)
        _, pool = runner.config_and_pool(ep.config_name)
        card = runner.public_card(ep)
        shown = {f["name"]: f["levels"] for f in card["factors"] if f["levels"]}
        levels = {c: [str(v) for v in shown.get(c) or pool[c].unique()] for c in pool.columns}
        return render_template(
            "episode.html",
            ep=ep,
            card=card,
            levels=levels,
            rounds=runner.shown_rounds(ep),
            rivals=rivals.public_rivals_view(ep, rstate),
            max_plate=rivals.PLAY_MAX_BATCH,
            error=request.args.get("error"),
        )

    @app.get("/api/v1/play/<episode_id>/map")
    def episode_space_map(episode_id: str) -> Response:
        """Public 2D reaction-space map (descriptors only, zero truth leakage) + rival summary."""
        from gymlab.web import rivals

        with store.locked(episode_id):
            ep = load(episode_id)
            rstate = rivals.sync_rivals(data, ep)
        _, pool = runner.config_and_pool(ep.config_name)
        card = runner.public_card(ep)
        shown = {f["name"]: f["levels"] for f in card["factors"] if f["levels"]}
        levels = {c: [str(v) for v in shown.get(c) or pool[c].unique()] for c in pool.columns}
        payload = rivals.build_space_map(ep, card, levels)
        payload["rivals"] = rivals.public_rivals_view(ep, rstate)
        resp = jsonify(payload)
        resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.post("/play/<episode_id>/round")
    def episode_round(episode_id: str) -> Response:
        from gymlab.web import rivals

        if not limiter.allow("round", client()):
            abort(429)
        with store.locked(episode_id):
            ep = load(episode_id)
            _, pool = runner.config_and_pool(ep.config_name)
            designs = []
            for i in range(rivals.PLAY_MAX_BATCH):
                if request.form.get(f"use_{i}") != "on":
                    continue
                designs.append({c: request.form.get(f"{c}_{i}", "") for c in pool.columns})
            try:
                runner.play_round(ep, designs, max_batch=rivals.PLAY_MAX_BATCH)
                store.save(ep)
                rivals.sync_rivals(data, ep)
            except runner.EpisodeError as e:
                return redirect(url_for("episode_page", episode_id=ep.id, error=str(e)))
        return redirect(url_for("episode_page", episode_id=ep.id))

    @app.post("/play/<episode_id>/finish")
    def episode_finish(episode_id: str) -> Response:
        from gymlab.web import rivals

        with store.locked(episode_id):
            ep = load(episode_id)
            runner.finish(ep)
            store.save(ep)
            rivals.sync_rivals(data, ep)
        return redirect(url_for("episode_page", episode_id=ep.id))

    # ---- agent API -----------------------------------------------------------------------

    @app.get("/api")
    def api_doc() -> str:
        return render_template("api.html", playable=runner.PLAYABLE)

    def api_error(msg: str, code: int = 400) -> tuple[Response, int]:
        return jsonify({"error": msg}), code

    @app.post("/api/v1/episodes")
    def api_create() -> tuple[Response, int]:
        if not limiter.allow("episode", client()):
            return api_error("too many episodes from this address; try later", 429)
        body: dict[str, Any] = request.get_json(silent=True) or {}
        try:
            ep = store.create(str(body.get("config", runner.PLAYABLE[0])), body.get("dials"))
        except runner.EpisodeError as e:
            return api_error(str(e))
        return jsonify({"episode_id": ep.id, "card": runner.public_card(ep)}), 201

    @app.get("/api/v1/episodes/<episode_id>")
    def api_get(episode_id: str) -> tuple[Response, int]:
        try:
            ep = store.load(episode_id)
        except KeyError:
            return api_error("no such episode", 404)
        return jsonify({**runner.public_record(ep), "card": runner.public_card(ep)}), 200

    @app.post("/api/v1/episodes/<episode_id>/rounds")
    def api_round(episode_id: str) -> tuple[Response, int]:
        if not limiter.allow("round", client()):
            return api_error("too many requests from this address; try later", 429)
        body: dict[str, Any] = request.get_json(silent=True) or {}
        with store.locked(episode_id):
            try:
                ep = store.load(episode_id)
            except KeyError:
                return api_error("no such episode", 404)
            try:
                runner.play_round(ep, body.get("designs", []), body.get("claims"))
            except runner.EpisodeError as e:
                return api_error(str(e))
            store.save(ep)
        shown = runner.shown_rounds(ep)[-1]  # anonymous names where the card uses them (D-073)
        return jsonify({**shown, "budget_left": runner.public_card(ep)["budget_left"]}), 200

    @app.post("/api/v1/episodes/<episode_id>/finish")
    def api_finish(episode_id: str) -> tuple[Response, int]:
        with store.locked(episode_id):
            try:
                ep = store.load(episode_id)
            except KeyError:
                return api_error("no such episode", 404)
            score = runner.finish(ep)
            store.save(ep)
        return jsonify({"episode_id": ep.id, "score": score}), 200

    @app.errorhandler(404)
    def not_found(_: Exception) -> tuple[str, int]:
        return render_template("error.html", code=404, message="That page does not exist."), 404

    @app.errorhandler(429)
    def too_many(_: Exception) -> tuple[str, int]:
        return render_template(
            "error.html", code=429, message="Too many requests from your address. Try again later."
        ), 429

    return app
