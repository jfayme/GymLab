"""Registry of raw data files and their copy into ``data/raw/`` (P0.2).

Third-party data are never committed (CLAUDE.md; docs/decisions.md, D-002). This module
rebuilds ``data/raw/`` from the sources in ``external/``: git clones at pinned commits,
files the PI supplied (pinned by SHA-256), and members of pinned archives. Every copied
file is checked against ``data/raw/MANIFEST.sha256``, which is committed.

    uv run python -m gymlab.data.raw sync            # copy and verify
    uv run python -m gymlab.data.raw sync --write-manifest   # first time only
    uv run python -m gymlab.data.raw verify          # check data/raw against the manifest
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from gymlab.data.archive import check_archive

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MANIFEST = RAW / "MANIFEST.sha256"


@dataclass(frozen=True)
class Source:
    name: str
    kind: Literal["git", "supplied", "archive"]
    location: str  # relative to the repository root
    pin: str  # commit hash for git; SHA-256 for supplied files and archives
    url: str


SOURCES: dict[str, Source] = {
    s.name: s
    for s in [
        Source(
            "edbo",
            "git",
            "external/edbo",
            "9b41eac3f6d9e520547702fd5b0c7ef6441625a4",
            "https://github.com/b-shields/edbo",
        ),
        Source(
            "hypbo",
            "git",
            "external/HypBO",
            "c3293fe8041c6d312e2476a6a93d0465f5f79981",
            "https://github.com/Ablatif6c/HypBO",
        ),
        Source(
            "burger2020_si",
            "supplied",
            "external/papers/41586_2020_2442_MOESM2_ESM.csv",
            "0beeaa80b1dbc369377d99b46858ffb835fdb540d7dd4c32e5bd6b2059b4215b",
            "https://doi.org/10.1038/s41586-020-2442-2 (Supplementary Data)",
        ),
        Source(
            "olympus",
            "git",
            "external/olympus",
            "440b6b58ebfcaa2391cff7e94b570fb4fda98d68",
            "https://github.com/the-matter-lab/olympus",
        ),
        Source(
            "kraken_si",
            "archive",
            "external/kraken_db/ja1c09718_si_002.zip",
            "a99f7c2d95c04f9b3dd0e69dbb1abe7d4da0d8b435e0ee55e2c3baf521555ebf",
            "https://doi.org/10.1021/jacs.1c09718 (Supporting Information, si_002)",
        ),
    ]
}


@dataclass(frozen=True)
class RawFile:
    source: str
    path: str  # inside the source (git path, archive member); "" for a supplied file
    dest: str  # relative to data/raw


_DA = "experiments/data/direct_arylation"
_DAX = "experiments/data/direct_arylation_extended"
_HER = "resources/functions/Burger et al. 2020/data"
_OLY = "src/olympus/datasets"

REGISTRY: tuple[RawFile, ...] = (
    # Shields et al. direct arylation: the 1,728-reaction grid and its component tables.
    RawFile("edbo", f"{_DA}/experiment_index.csv", "shields/experiment_index.csv"),
    RawFile("edbo", f"{_DA}/ligand-list.csv", "shields/ligand-list.csv"),
    RawFile("edbo", f"{_DA}/base-list.csv", "shields/base-list.csv"),
    RawFile("edbo", f"{_DA}/solvent-list.csv", "shields/solvent-list.csv"),
    RawFile("edbo", f"{_DA}/ligand-boltzmann_dft.csv", "shields/ligand-boltzmann_dft.csv"),
    RawFile("edbo", f"{_DA}/base_dft.csv", "shields/base_dft.csv"),
    RawFile("edbo", f"{_DA}/solvent_dft.csv", "shields/solvent_dft.csv"),
    # Extended set (2 new ligands, 256 runs): the final test tier, used once.
    RawFile("edbo", f"{_DAX}/experiment_index.csv", "shields_extended/experiment_index.csv"),
    RawFile(
        "edbo", f"{_DAX}/ligand-boltzmann_dft.csv", "shields_extended/ligand-boltzmann_dft.csv"
    ),
    # Reference trajectories (R14): EDBO GP-EI runs and the human optimisation game.
    RawFile(
        "edbo",
        "experiments/arylation_bo_results_GP-EI_bs=5.csv",
        "shields_reference/arylation_bo_results_GP-EI_bs=5.csv",
    ),
    RawFile(
        "edbo",
        "experiments/arylation_game_summary.csv",
        "shields_reference/arylation_game_summary.csv",
    ),
    # HypBO packaging of Burger et al. (photocatalytic hydrogen evolution).
    RawFile("hypbo", f"{_HER}/her_data_bb.csv", "hypbo/her_data_bb.csv"),
    RawFile("hypbo", f"{_HER}/her_data_combined.csv", "hypbo/her_data_combined.csv"),
    RawFile("hypbo", f"{_HER}/her_data_sc.xlsx", "hypbo/her_data_sc.xlsx"),
    # Burger et al. original supplementary data (resolves HypBO units and "SC", P0.3).
    RawFile("burger2020_si", "", "burger2020/41586_2020_2442_MOESM2_ESM.csv"),
    # kraken DFT and xTB descriptor tables (catalogue, P0.4).
    RawFile("kraken_si", "descriptors.xlsx", "kraken/descriptors.xlsx"),
    # Olympus datasets for the generality tests P1.11 and P1.12 (data only; Olympus itself is
    # never installed, CLAUDE.md). Perera et al. 2018 Suzuki grid with its DFT descriptors,
    # Ahneman et al. 2018 Buchwald-Hartwig case a, and the four Reizman Suzuki cases.
    *(
        RawFile("olympus", f"{_OLY}/dataset_{d}/{f}", f"olympus/{d}/{f}")
        for d, files in (
            ("suzuki_edbo", ("data.csv", "descriptors_dft.csv", "config.json", "description.txt")),
            ("buchwald_a", ("data.csv", "config.json", "description.txt")),
            *(
                (f"suzuki_{c}", ("data.csv", "config.json", "description.txt"))
                for c in ("i", "ii", "iii", "iv")
            ),
        )
        for f in files
    ),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path = MANIFEST) -> dict[str, str]:
    entries: dict[str, str] = {}
    if not path.exists():
        return entries
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        digest, name = line.split(maxsplit=1)
        entries[name.strip()] = digest
    return entries


def write_manifest(entries: dict[str, str], path: Path = MANIFEST) -> None:
    lines = ["# SHA-256 of every file in data/raw (gymlab.data.raw). Files are git-ignored."]
    lines += [f"{entries[name]}  {name}" for name in sorted(entries)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def _check_source(source: Source, root: Path) -> None:
    location = root / source.location
    if not location.exists():
        raise FileNotFoundError(f"{source.name}: {location} is missing (see docs/data_cards)")
    if source.kind == "git":
        head = _git(location, "rev-parse", "HEAD")
        if head != source.pin:
            raise ValueError(f"{source.name}: clone is at {head}, expected {source.pin}")
    elif sha256(location) != source.pin:
        raise ValueError(f"{source.name}: {location} does not match its pinned SHA-256")


def _copy(item: RawFile, source: Source, root: Path, raw: Path) -> Path:
    target = raw / item.dest
    target.parent.mkdir(parents=True, exist_ok=True)
    location = root / source.location
    if source.kind == "git":
        src = location / item.path
        # The working-tree file must be byte-identical to the committed blob (no CRLF edits).
        if _git(location, "hash-object", item.path) != _git(
            location, "rev-parse", f"HEAD:{item.path}"
        ):
            raise ValueError(f"{source.name}: {item.path} differs from the committed file")
        shutil.copyfile(src, target)
    elif source.kind == "supplied":
        shutil.copyfile(location, target)
    else:
        check_archive(location)
        with zipfile.ZipFile(location) as archive, archive.open(item.path) as src_handle:
            with open(target, "wb") as out:
                shutil.copyfileobj(src_handle, out)
    return target


def sync(
    root: Path = ROOT,
    raw: Path | None = None,
    write: bool = False,
    registry: Sequence[RawFile] = REGISTRY,
    sources: dict[str, Source] = SOURCES,
) -> dict[str, str]:
    """Copy every registered file into data/raw and verify it against the manifest."""
    raw = raw or root / "data" / "raw"
    manifest_path = raw / "MANIFEST.sha256"
    for source in {sources[item.source] for item in registry}:
        _check_source(source, root)
    found = {}
    for item in registry:
        target = _copy(item, sources[item.source], root, raw)
        found[item.dest] = sha256(target)
    if write:
        write_manifest(found, manifest_path)
    else:
        _compare(found, read_manifest(manifest_path))
    return found


def verify(raw: Path = RAW) -> dict[str, str]:
    """Check the files in data/raw against the manifest."""
    expected = read_manifest(raw / "MANIFEST.sha256")
    if not expected:
        raise FileNotFoundError(f"no manifest in {raw}")
    found = {name: sha256(raw / name) for name in expected if (raw / name).exists()}
    _compare(found, expected)
    return found


def _compare(found: dict[str, str], expected: dict[str, str]) -> None:
    missing = sorted(set(expected) - set(found))
    extra = sorted(set(found) - set(expected))
    wrong = sorted(n for n in set(found) & set(expected) if found[n] != expected[n])
    if missing or extra or wrong:
        raise ValueError(f"manifest mismatch: missing={missing} unregistered={extra} wrong={wrong}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gymlab.data.raw")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sync", help="copy registered files into data/raw and verify them")
    s.add_argument("--write-manifest", action="store_true")
    sub.add_parser("verify", help="check data/raw against the manifest")
    args = parser.parse_args(argv)
    found = sync(write=args.write_manifest) if args.command == "sync" else verify()
    for name in sorted(found):
        print(f"{found[name]}  {name}")
    print(f"{len(found)} files ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
