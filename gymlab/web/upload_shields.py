"""Install the unmodified 1,728-point Shields reference grid on the website's data volume.

    # PowerShell, from the repository folder, with GYMLAB_ADMIN_TOKEN set in Railway's variables:
    $env:GYMLAB_ADMIN_TOKEN = "<token>"
    python -m gymlab.web.upload_shields https://gymlab.up.railway.app

Like ``upload_phosphines``, the raw Shields yields never enter Git or the Docker image (D-002):
they travel once from this computer to ``/app/data/reference/shields_real_grid.json`` on the
Railway volume, verified against the pinned SHA-256 in ``gymlab/web/reference.py``.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import urllib.request

from gymlab.web import reference


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.web.upload_shields")
    parser.add_argument("site", help="the website's address, e.g. https://gymlab.up.railway.app")
    args = parser.parse_args(argv)
    token = os.environ.get("GYMLAB_ADMIN_TOKEN", "")
    if not token:
        print("Set GYMLAB_ADMIN_TOKEN to the token in Railway's variables first.", file=sys.stderr)
        return 2
    try:
        data = reference.build_reference_bytes()
    except FileNotFoundError as e:
        print(f"Local Shields raw data missing: {e}", file=sys.stderr)
        return 2
    if reference.payload_sha256(data) != reference.SHIELDS_REFERENCE_SHA256:
        print("Local Shields reference hash differs from the pinned value.", file=sys.stderr)
        return 2
    req = urllib.request.Request(
        args.site.rstrip("/") + "/admin/shields-reference",
        data=data,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "gymlab-upload",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            print(resp.status, resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        print(e.code, e.read().decode("utf-8", "replace"), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
