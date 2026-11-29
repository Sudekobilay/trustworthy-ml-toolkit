"""SHA-256 ve artifact manifesti testleri."""

from pathlib import Path

import pytest

from core_engine.security.integrity import (
    IntegrityError,
    build_manifest,
    sha256_file,
    verify_manifest,
)


def test_known_sha256_value(tmp_path: Path) -> None:
    path = tmp_path / "sample.bin"
    path.write_bytes(b"abc")

    assert sha256_file(path) == (
        "ba7816bf8f01cfea414140de5dae2223"
        "b00361a396177a9cb410ff61f20015ad"
    )


def test_unchanged_files_pass(tmp_path: Path) -> None:
    (tmp_path / "model.pt").write_bytes(b"model")
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    names = ["model.pt", "config.json"]

    manifest = build_manifest(tmp_path, names)
    verify_manifest(tmp_path, manifest, expected_files=names)


def test_changed_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "model.pt"
    path.write_bytes(b"original")
    manifest = build_manifest(tmp_path, ["model.pt"])

    path.write_bytes(b"changed")

    with pytest.raises(IntegrityError, match="eşleşmiyor"):
        verify_manifest(tmp_path, manifest, ["model.pt"])


def test_missing_file_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "model.pt"
    path.write_bytes(b"original")
    manifest = build_manifest(tmp_path, ["model.pt"])
    path.unlink()

    with pytest.raises(IntegrityError, match="bulunamadı"):
        verify_manifest(tmp_path, manifest, ["model.pt"])


def test_removed_manifest_entry_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "model.pt").write_bytes(b"model")
    manifest = build_manifest(tmp_path, ["model.pt"])
    manifest["files"] = {}

    with pytest.raises(IntegrityError, match="tamamını"):
        verify_manifest(tmp_path, manifest, ["model.pt"])


def test_path_traversal_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(IntegrityError, match="dosya adı"):
        build_manifest(tmp_path, ["../outside.pt"])


def test_invalid_hash_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "model.pt").write_bytes(b"model")
    manifest = {
        "format_version": 1,
        "algorithm": "sha256",
        "files": {"model.pt": "invalid"},
    }

    with pytest.raises(IntegrityError, match="SHA-256"):
        verify_manifest(tmp_path, manifest, ["model.pt"])