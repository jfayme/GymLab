"""Safe inspection and extraction of zip archives (Phase 0 safety rules).

Archives in ``external/`` are untrusted data. Before anything is extracted, every entry is
checked for absolute paths, drive letters, ``..`` components and symbolic links, and the
resolved destination must stay inside the target folder. Nothing is ever executed or
unpickled from an archive.
"""

from __future__ import annotations

import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


class UnsafeArchiveError(ValueError):
    """An archive entry could write outside the destination or is a link."""


@dataclass(frozen=True)
class Entry:
    name: str
    size: int
    compressed: int
    is_dir: bool


def _entry_problem(info: zipfile.ZipInfo) -> str | None:
    name = info.filename.replace("\\", "/")
    if name.startswith("/"):
        return "absolute path"
    if len(name) >= 2 and name[1] == ":":
        return "drive letter"
    if ".." in PurePosixPath(name).parts:
        return "'..' component"
    mode = info.external_attr >> 16
    if stat.S_ISLNK(mode):
        return "symbolic link"
    return None


def check_archive(path: str | Path) -> list[Entry]:
    """List the entries of a zip archive, raising if any entry is unsafe."""
    with zipfile.ZipFile(path) as archive:
        entries = []
        problems = []
        for info in archive.infolist():
            problem = _entry_problem(info)
            if problem:
                problems.append(f"{info.filename!r}: {problem}")
            entries.append(Entry(info.filename, info.file_size, info.compress_size, info.is_dir()))
    if problems:
        raise UnsafeArchiveError(f"{path}: unsafe entries: " + "; ".join(problems))
    return entries


def safe_extract(
    path: str | Path, dest: str | Path, members: list[str] | None = None
) -> list[Path]:
    """Extract (selected) entries after checking every entry of the archive."""
    check_archive(path)
    root = Path(dest).resolve()
    root.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with zipfile.ZipFile(path) as archive:
        wanted = archive.infolist() if members is None else [archive.getinfo(m) for m in members]
        for info in wanted:
            target = (root / info.filename).resolve()
            if not target.is_relative_to(root):
                raise UnsafeArchiveError(f"{info.filename!r} resolves outside {root}")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as src, open(target, "wb") as out:
                while chunk := src.read(1 << 20):
                    out.write(chunk)
            written.append(target)
    return written
