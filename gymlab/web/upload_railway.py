"""One-command uploader for Railway's persistent ``/app/data`` volume.

    $env:GYMLAB_ADMIN_TOKEN = "<token>"
    python -m gymlab.web.upload_railway https://gymlab.up.railway.app

Installs all three volume-only assets that stay out of Git (D-002, D-021, D-093):
1. The 1,728 unmodified Shields experimental yields (``/admin/shields-reference``) for Tab 1.
2. The 92 in-domain phosphine 2D chemical structures (``/admin/ligand-structures``) for Tab 3.
3. The 82 eligible Lapkin solvents + descriptors + 2D structures (``/admin/solvents``) for Tab 3.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import urllib.request

from gymlab.web import reference, structures


def _post(url: str, token: str, data: bytes, label: str) -> bool:
    req = urllib.request.Request(
        url,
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
            print(f"[{label}] {resp.status} {resp.read().decode('utf-8')}")
            return True
    except urllib.error.HTTPError as e:
        print(f"[{label}] {e.code} {e.read().decode('utf-8', 'replace')}", file=sys.stderr)
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.web.upload_railway")
    parser.add_argument("site", help="the website's address, e.g. https://gymlab.up.railway.app")
    args = parser.parse_args(argv)
    token = os.environ.get("GYMLAB_ADMIN_TOKEN", "")
    if not token:
        print("Set GYMLAB_ADMIN_TOKEN to the token in Railway's variables first.", file=sys.stderr)
        return 2
    base = args.site.rstrip("/")

    shields_bytes = reference.build_reference_bytes()
    if reference.payload_sha256(shields_bytes) != reference.SHIELDS_REFERENCE_SHA256:
        print("Shields reference SHA-256 differs from pinned value.", file=sys.stderr)
        return 2

    lig_bytes = structures.build_ligand_structures_bytes()
    if structures.payload_sha256(lig_bytes) != structures.LIGAND_STRUCTURES_SHA256:
        print("Ligand structures SHA-256 differs from pinned value.", file=sys.stderr)
        return 2

    solv_bytes = structures.build_solvent_bundle_bytes()
    if structures.payload_sha256(solv_bytes) != structures.SOLVENT_BUNDLE_SHA256:
        print("Solvent bundle SHA-256 differs from pinned value.", file=sys.stderr)
        return 2

    ok1 = _post(f"{base}/admin/shields-reference", token, shields_bytes, "shields-reference")
    ok2 = _post(f"{base}/admin/ligand-structures", token, lig_bytes, "ligand-structures")
    ok3 = _post(f"{base}/admin/solvents", token, solv_bytes, "solvents")
    return 0 if (ok1 and ok2 and ok3) else 1


if __name__ == "__main__":
    raise SystemExit(main())
