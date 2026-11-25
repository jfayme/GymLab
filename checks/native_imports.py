"""Import every compiled extension module of the named packages and report any that fail.

Why: Windows Smart App Control blocks unsigned native libraries that lack cloud reputation,
so a package can import at the top level and still fail later inside a submodule (RDKit
2026.9.2 did, in ``rdkit.DataStructs.cDataStructs``). This script imports every ``.pyd`` /
``.so`` of each package, so a blocked file shows up at once (docs/decisions.md, D-016).

Usage:  uv run python checks/native_imports.py rdkit numpy scipy
Exit status 1 if any file is blocked by Application Control, else 0. Other import errors
(for example a private module that cannot be imported on its own) are listed but not fatal.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

SUFFIXES = (".pyd", ".so")


def compiled_modules(package: str) -> list[str]:
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit(f"{package}: not an installed package")
    root = Path(next(iter(spec.submodule_search_locations)))
    names = []
    for path in sorted(root.rglob("*")):
        if path.suffix not in SUFFIXES:
            continue
        parts = list(path.relative_to(root).parts)
        parts[-1] = parts[-1].split(".")[0]  # drop .cp311-win_amd64.pyd and similar
        if any(not p.isidentifier() for p in parts):
            continue
        names.append(".".join([package, *parts]))
    return names


def main(packages: list[str]) -> int:
    blocked_total = 0
    for package in packages:
        modules = compiled_modules(package)
        blocked: list[str] = []
        other: list[str] = []
        for name in modules:
            try:
                importlib.import_module(name)
            except Exception as exc:  # report every failure
                message = f"{name}: {type(exc).__name__}: {str(exc)[:150]}"
                (blocked if "Application Control" in str(exc) else other).append(message)
        version = getattr(sys.modules.get(package), "__version__", "?")
        print(
            f"{package} {version}: {len(modules)} compiled modules, "
            f"{len(blocked)} BLOCKED, {len(other)} other import errors"
        )
        for message in blocked:
            print(f"    BLOCKED {message}")
        for message in other:
            print(f"    other   {message}")
        blocked_total += len(blocked)
    return 1 if blocked_total else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:] or ["rdkit"]))
