"""Build a self-contained viewer HTML file (EXECUTION_PLAN.md, Section 10; P1.10).

    uv run python -m gymlab.viz.build dev --version 1     # the Shields development world
    uv run python -m gymlab.viz.build prior --seed 3      # a world drawn from the prior

Three.js is pinned to r159 (the last release with a single-file build) and inlined, with the
data embedded as JSON, so the file opens offline. The library is third-party (MIT): it lives in
the git-ignored ``external/threejs/`` and is checked against its SHA-256 before use.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from gymlab.viz.export import export_world
from gymlab.worlds.world import World

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = Path(__file__).parent / "template" / "viewer.html"
THREE = ROOT / "external" / "threejs" / "three-0.159.0.min.js"
THREE_SHA256 = "7b1c5d75b28d9de15042e2b374f83566d8c7146697af8fdeb4558b0fb528a585"
THREE_URL = "https://cdn.jsdelivr.net/npm/three@0.159.0/build/three.min.js"
WORLDS = ROOT / "reports" / "worlds"


def three_js() -> str:
    if not THREE.exists():
        raise FileNotFoundError(
            f"{THREE} is missing: download {THREE_URL} (SHA-256 {THREE_SHA256})"
        )
    data = THREE.read_bytes()
    if hashlib.sha256(data).hexdigest() != THREE_SHA256:
        raise ValueError(f"{THREE}: checksum mismatch")
    return data.decode("utf-8")


def render(data: dict[str, Any]) -> str:
    html = TEMPLATE.read_text(encoding="utf-8")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    return html.replace("/*__THREE__*/", three_js()).replace("/*__DATA__*/null", payload)


def write_viewer(world: World, name: str, measured: Any = None, seed: int = 0) -> Path:
    WORLDS.mkdir(parents=True, exist_ok=True)
    data = export_world(world, measured=measured, seed=seed)
    path = WORLDS / f"{name}.html"
    path.write_text(render(data), encoding="utf-8")
    (WORLDS / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    return path


def development_world(version: int) -> tuple[World, Any]:
    """Draw 0 of the reference fit (all 1,728 points; P1.8), and the real grid aligned with
    the candidate pool for the parity plot."""
    from gymlab.calibrate.model import world_params
    from gymlab.validate.protocol import DESIGN, _context
    from gymlab.validate.sensitivity import REF_OUT
    from gymlab.worlds.design import candidate_pool
    from gymlab.worlds.sampler import make_world

    c = _context()
    meta = json.loads((REF_OUT / f"v{version}.json").read_text(encoding="utf-8"))
    ch = meta["changes"]
    spec = c["spec"].with_structure(matching=tuple(tuple(p) for p in ch["matching"]),
                                    product_inhibition=ch["product_inhibition"],
                                    off_cycle=ch["off_cycle"], template=ch["template"])  # fmt: skip
    post = np.load(REF_OUT / f"v{version}_posterior.npz")
    wp = world_params(spec, {k: post[k][0] for k in post.files})
    world = make_world(c["cfg"], wp, c["enc"], draw_index=0, seed=20261125)
    pool = candidate_pool(c["cfg"])
    merged = pool.merge(c["grid"], on=DESIGN, how="left")
    return world, merged["yield"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.viz.build")
    parser.add_argument("which", choices=("dev", "prior"))
    parser.add_argument("--version", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.which == "dev":
        world, measured = development_world(args.version)
        print(write_viewer(world, "shields_dev", measured=measured))
    else:
        from gymlab.config import load_config
        from gymlab.worlds.sampler import prior_world

        cfg = load_config(ROOT / "configs" / "chemistry" / "shields_direct_arylation.yaml")
        print(write_viewer(prior_world(cfg, args.seed), f"shields_prior_{args.seed}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
