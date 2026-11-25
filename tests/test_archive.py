"""Safe archive handling: unsafe entries are refused before anything is written."""

from __future__ import annotations

import stat
import zipfile
from pathlib import Path

import pytest

from gymlab.data.archive import UnsafeArchiveError, check_archive, safe_extract


def _zip(path: Path, entries: dict[str, bytes], link: str | None = None) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
        if link is not None:
            info = zipfile.ZipInfo(link)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(info, "/etc/passwd")
    return path


def test_safe_archive_extracts(tmp_path: Path) -> None:
    archive = _zip(tmp_path / "ok.zip", {"a/b.csv": b"x,y\n1,2\n", "c.txt": b"hi"})
    entries = check_archive(archive)
    assert {e.name for e in entries} == {"a/b.csv", "c.txt"}
    written = safe_extract(archive, tmp_path / "out", members=["a/b.csv"])
    assert [p.name for p in written] == ["b.csv"]
    assert (tmp_path / "out" / "a" / "b.csv").read_bytes() == b"x,y\n1,2\n"
    assert not (tmp_path / "out" / "c.txt").exists()


@pytest.mark.parametrize(
    "name", ["../evil.txt", "a/../../evil.txt", "/abs/evil.txt", "C:/evil.txt", "a\\..\\..\\e"]
)
def test_unsafe_paths_refused(tmp_path: Path, name: str) -> None:
    archive = _zip(tmp_path / "bad.zip", {"fine.txt": b"ok", name: b"bad"})
    with pytest.raises(UnsafeArchiveError):
        check_archive(archive)
    with pytest.raises(UnsafeArchiveError):
        safe_extract(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "evil.txt").exists()


def test_symbolic_link_refused(tmp_path: Path) -> None:
    archive = _zip(tmp_path / "link.zip", {"fine.txt": b"ok"}, link="passwd")
    with pytest.raises(UnsafeArchiveError, match="symbolic link"):
        check_archive(archive)
