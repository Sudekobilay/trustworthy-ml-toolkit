"""Açıklama arka planı paketini modelle eşleştirerek yükleme.

API'nin elinde eğitim verisi yoktur. Shapley açıklaması için gereken
arka plan kayıtları (train'den seçilmiş küçük bir örnek) bu yüzden ayrı bir
pakette saklanır. Paket, OOD paketi gibi, hangi modele ait olduğunu dosya
özetleriyle kanıtlar; model değişirse yükleme reddedilir.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from core_engine.security.integrity import IntegrityError, verify_manifest

MODEL_FILES = ["model_state.pt", "preprocessing.json", "report.json"]
BACKGROUND_FILES = ["background.json"]
MAX_BACKGROUND = 1000


@dataclass(frozen=True)
class LoadedBackground:
    """Doğrulanmış arka plan kayıtları."""

    numerical: NDArray[np.float64]
    categories: NDArray[np.int64]
    feature_names: tuple[str, ...]
    category_name: str
    bundle_sha256: str
    # All categorical columns (m, k); format 1 bundles have k = 1.
    categorical: NDArray[np.int64] | None = None
    category_names: tuple[str, ...] = ()


def _read_json(path: Path) -> object:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_bound_background(
    background_directory: str | Path,
    model_directory: str | Path,
) -> LoadedBackground:
    """Arka plan paketini ve model bağlantısını doğrulayarak yükle."""
    root = Path(background_directory).resolve()
    model_root = Path(model_directory).resolve()

    manifest_bytes = (root / "integrity_manifest.json").read_bytes()
    verify_manifest(
        root,
        json.loads(manifest_bytes.decode("utf-8")),
        expected_files=BACKGROUND_FILES,
    )
    verify_manifest(
        model_root,
        _read_json(model_root / "integrity_manifest.json"),
        expected_files=MODEL_FILES,
    )

    record = _read_json(root / "background.json")
    report = _read_json(model_root / "report.json")

    if not isinstance(record, dict) or not isinstance(report, dict):
        raise ValueError("Arka plan kaydı ve model raporu nesne olmalıdır.")

    version = record.get("format_version")
    if version not in (1, 2) or record.get("test_evaluated") is not False:
        raise ValueError("Desteklenmeyen arka plan paketi.")

    selection = record.get("selection")
    if not isinstance(selection, dict) or selection.get("split") != "train":
        raise ValueError("Arka plan yalnızca train verisinden seçilmelidir.")

    binding = record.get("model_binding")
    if not isinstance(binding, dict) or binding.get("artifact_id") != model_root.name:
        raise IntegrityError("Arka plan paketinin model kimliği eşleşmiyor.")

    verify_manifest(
        model_root,
        {"format_version": 1, "algorithm": "sha256", "files": binding.get("files")},
        expected_files=MODEL_FILES,
    )

    feature_names = record.get("feature_names")
    if feature_names != report.get("feature_names"):
        raise ValueError("Arka plan ve model özellik sırası eşleşmiyor.")

    numerical = np.asarray(record.get("numerical"), dtype=np.float64)
    if version == 1:
        category_name = record.get("category_name")
        if not isinstance(category_name, str) or not category_name:
            raise ValueError("Kategori adı geçersiz.")
        category_names = [category_name]
        categories = np.asarray(record.get("categories"))
        if categories.shape != (numerical.shape[0],):
            raise ValueError("Arka plan kategori verisi geçersiz.")
        categorical = categories.reshape(-1, 1)
    else:
        # Format 2: several categorical columns, one per original feature.
        category_names = record.get("category_names")
        if (
            not isinstance(category_names, list)
            or not category_names
            or any(not isinstance(n, str) or not n for n in category_names)
            or len(set(category_names)) != len(category_names)
        ):
            raise ValueError("Kategori adları geçersiz.")
        expected = report.get("categorical_feature_names")
        if expected is not None and category_names != expected:
            raise ValueError("Arka plan ve model kategori sırası eşleşmiyor.")
        categorical = np.asarray(record.get("categorical"))

    if (
        numerical.ndim != 2
        or numerical.shape[1] != len(feature_names)
        or not 0 < numerical.shape[0] <= MAX_BACKGROUND
        or not np.isfinite(numerical).all()
    ):
        raise ValueError("Arka plan sayısal verisi geçersiz.")

    if (
        categorical.shape != (numerical.shape[0], len(category_names))
        or categorical.dtype.kind not in "iu"
        or (categorical < 0).any()
    ):
        raise ValueError("Arka plan kategori verisi geçersiz.")

    categorical = categorical.astype(np.int64)
    return LoadedBackground(
        numerical=numerical,
        categories=categorical[:, 0].copy(),
        feature_names=tuple(feature_names),
        category_name=category_names[0],
        bundle_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        categorical=categorical,
        category_names=tuple(category_names),
    )
