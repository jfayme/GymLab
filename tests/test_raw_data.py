"""Raw-data registry (P0.2): copies are checked against pinned sources and the manifest."""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pytest

from gymlab.data.raw import (
    RAW,
    REGISTRY,
    SOURCES,
    RawFile,
    Source,
    read_manifest,
    sync,
    verify,
    write_manifest,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _supplied(tmp_path: Path, data: bytes) -> tuple[list[RawFile], dict[str, Source]]:
    (tmp_path / "ext").mkdir()
    (tmp_path / "ext" / "table.csv").write_bytes(data)
    sources = {"s": Source("s", "supplied", "ext/table.csv", _sha(b"a,b\n1,2\n"), "test")}
    return [RawFile("s", "", "set/table.csv")], sources


def test_sync_writes_and_then_checks_manifest(tmp_path: Path) -> None:
    registry, sources = _supplied(tmp_path, b"a,b\n1,2\n")
    raw = tmp_path / "raw"
    raw.mkdir()
    found = sync(tmp_path, raw, write=True, registry=registry, sources=sources)
    assert found == {"set/table.csv": _sha(b"a,b\n1,2\n")}
    assert read_manifest(raw / "MANIFEST.sha256") == found
    assert sync(tmp_path, raw, registry=registry, sources=sources) == found
    assert verify(raw) == found
    (raw / "set" / "table.csv").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="wrong"):
        verify(raw)


def test_supplied_file_must_match_its_pin(tmp_path: Path) -> None:
    registry, sources = _supplied(tmp_path, b"a,b\n9,9\n")
    with pytest.raises(ValueError, match="pinned SHA-256"):
        sync(tmp_path, tmp_path / "raw", write=True, registry=registry, sources=sources)


def test_archive_member_copied_after_safety_check(tmp_path: Path) -> None:
    (tmp_path / "ext").mkdir()
    zpath = tmp_path / "ext" / "si.zip"
    with zipfile.ZipFile(zpath, "w") as archive:
        archive.writestr("descriptors.csv", "id,x\n1,2\n")
    sources = {"z": Source("z", "archive", "ext/si.zip", _sha(zpath.read_bytes()), "test")}
    registry = [RawFile("z", "descriptors.csv", "k/descriptors.csv")]
    found = sync(tmp_path, tmp_path / "raw", write=True, registry=registry, sources=sources)
    assert found["k/descriptors.csv"] == _sha(b"id,x\n1,2\n")


def test_manifest_mismatch_reports_missing_and_unregistered(tmp_path: Path) -> None:
    registry, sources = _supplied(tmp_path, b"a,b\n1,2\n")
    raw = tmp_path / "raw"
    raw.mkdir()
    write_manifest({"other/file.csv": "0" * 64}, raw / "MANIFEST.sha256")
    with pytest.raises(ValueError, match=r"missing=\['other/file\.csv'\]"):
        sync(tmp_path, raw, registry=registry, sources=sources)


def test_registry_is_consistent() -> None:
    dests = [item.dest for item in REGISTRY]
    assert len(dests) == len(set(dests))
    assert all(item.source in SOURCES for item in REGISTRY)
    # The extended EDBO set is the test tier: kept in its own folder, apart from the grid.
    assert any(d.startswith("shields_extended/") for d in dests)
    assert set(read_manifest()) == set(dests)


@pytest.mark.data
def test_local_raw_data_match_manifest() -> None:
    expected = read_manifest()
    if not all((RAW / name).exists() for name in expected):
        pytest.skip("data/raw not populated (run: python -m gymlab.data.raw sync)")
    assert verify() == expected
