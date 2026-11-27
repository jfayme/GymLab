"""Install the kraken-derived phosphine table on the website's data volume (D-070).

    # PowerShell, from the repository folder, with the token set in Railway's variables:
    $env:GYMLAB_ADMIN_TOKEN = "<token>"
    uv run python -m gymlab.web.upload_phosphines https://gymlab.up.railway.app

The table never enters the repository or the image (D-021): it travels once, from this
computer to the site's volume. The site accepts only a table whose SHA-256 is pinned in
``gymlab/descriptors/lookup.py``, and this script checks the same before sending anything. It
sends the table of the playable configuration's catalogue version (v1 for model version 3,
D-077) unless ``--catalogue`` names another.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import urllib.request

from gymlab.descriptors import lookup


def _site_catalogue() -> str:
    """The catalogue version of the configuration the website plays."""
    from gymlab.config import load_config
    from gymlab.episode.runner import PLAYABLE, ROOT

    return load_config(ROOT / "configs" / "chemistry" / f"{PLAYABLE[0]}.yaml").catalogue


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.web.upload_phosphines")
    parser.add_argument("site", help="the website's address, e.g. https://gymlab.up.railway.app")
    parser.add_argument(
        "--catalogue",
        default=None,
        help="catalogue version to send (default: the playable configuration's)",
    )
    args = parser.parse_args(argv)
    token = os.environ.get("GYMLAB_ADMIN_TOKEN", "")
    if not token:
        print("Set GYMLAB_ADMIN_TOKEN to the token in Railway's variables first.", file=sys.stderr)
        return 2
    version = args.catalogue or _site_catalogue()
    if version not in lookup.PHOSPHINES_SHA256_BY_VERSION:
        print(f"No pinned table for catalogue {version!r}.", file=sys.stderr)
        return 2
    path = lookup.phosphine_path(version)
    if not path.exists():
        builder = "build" if version == "v0" else f"build_{version}"
        print(f"{path} is missing: run python -m gymlab.descriptors.{builder}", file=sys.stderr)
        return 2
    data = path.read_bytes()
    if lookup.table_sha256(data) != lookup.PHOSPHINES_SHA256_BY_VERSION[version]:
        print("The local table differs from the pinned one; rebuild it.", file=sys.stderr)
        return 2
    request = urllib.request.Request(
        args.site.rstrip("/") + "/admin/phosphines",
        data=data,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "text/csv",
            "User-Agent": "gymlab-upload",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            print(response.status, response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        print(e.code, e.read().decode("utf-8", "replace"), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
