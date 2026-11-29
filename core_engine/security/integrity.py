"""Yerel artifact dosyaları için SHA-256 bütünlük kontrolü."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from pathlib import Path


class IntegrityError(ValueError):
    """Dosya beklenen bütünlük bilgisini karşılamadığında kullanılır."""


def sha256_file(path: str | Path) -> str:
    """Dosyayı tamamen RAM'e almadan SHA-256 özetini hesapla."""
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)

    return digest.hexdigest()


def _local_file(directory: Path, filename: str) -> Path:
    """Yalnızca klasör içindeki doğrudan dosyalara izin ver."""
    if (
        not isinstance(filename, str)
        or not filename
        or filename in (".", "..")
        or "/" in filename
        or "\\" in filename
        or ":" in filename
    ):
        raise IntegrityError("Geçersiz artifact dosya adı.")

    candidate = directory / filename

    # Manifestteki dosyanın başka bir konuma işaret etmesini engelle.
    if candidate.is_symlink():
        raise IntegrityError("Sembolik bağlantı kabul edilmiyor.")

    if candidate.resolve().parent != directory:
        raise IntegrityError("Dosya artifact klasörünün dışında.")

    if not candidate.is_file():
        raise IntegrityError(f"Dosya bulunamadı: {filename}")

    return candidate


def build_manifest(
    directory: str | Path,
    filenames: Sequence[str],
) -> dict[str, object]:
    """Seçilen dosyaların mevcut özetlerini üret.

    Bu işlem dosyaların güvenilir olduğunu kanıtlamaz.
    Yalnızca mevcut durumlarını referans olarak kaydeder.
    """
    root = Path(directory).resolve()

    if isinstance(filenames, (str, bytes)) or not filenames:
        raise ValueError("Dosya adları boş olmayan bir liste olmalıdır.")

    hashes: dict[str, str] = {}

    for filename in filenames:
        path = _local_file(root, filename)

        if filename in hashes:
            raise ValueError("Tekrarlanan dosya adı.")

        hashes[filename] = sha256_file(path)

    return {
        "format_version": 1,
        "algorithm": "sha256",
        "files": hashes,
    }


def verify_manifest(
    directory: str | Path,
    manifest: object,
    expected_files: Sequence[str],
) -> None:
    """Beklenen dosya listesini ve bütün SHA-256 özetlerini doğrula.

    Manifest, çağıran kodun sağladığı referanstır.
    Dosyalar kontrol sırasında değiştirilmemelidir.
    """
    root = Path(directory).resolve()

    if not isinstance(manifest, dict):
        raise IntegrityError("Manifest bir JSON nesnesi olmalıdır.")

    if set(manifest) != {"format_version", "algorithm", "files"}:
        raise IntegrityError("Manifest alanları geçersiz.")

    if (
        type(manifest["format_version"]) is not int
        or manifest["format_version"] != 1
        or manifest["algorithm"] != "sha256"
    ):
        raise IntegrityError("Desteklenmeyen manifest biçimi.")

    if (
        isinstance(expected_files, (str, bytes))
        or not expected_files
        or len(set(expected_files)) != len(expected_files)
    ):
        raise ValueError("Beklenen dosya listesi geçersiz.")

    hashes = manifest["files"]

    if not isinstance(hashes, dict) or set(hashes) != set(expected_files):
        raise IntegrityError("Manifest beklenen dosyaların tamamını içermeli.")

    for filename, expected_hash in hashes.items():
        if (
            not isinstance(expected_hash, str)
            or re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None
        ):
            raise IntegrityError("Geçersiz SHA-256 özeti.")

        path = _local_file(root, filename)

        if sha256_file(path) != expected_hash:
            raise IntegrityError(f"Dosya özeti eşleşmiyor: {filename}")