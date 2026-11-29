"""Yerel eğitim çıktılarından model ve ön işleme yükleme."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from core_engine.features.standardization import StreamingStandardizer
from core_engine.ml_engine.models import TabularMLP
from core_engine.security.integrity import IntegrityError, verify_manifest


@dataclass(frozen=True)
class LoadedArtifacts:
    """Birlikte kullanılacak model, dönüşüm ve deney raporu."""

    model: TabularMLP
    scaler: StreamingStandardizer
    report: dict[str, Any]


def _resolve_local_file(directory: Path, filename: object) -> Path:
    """Artifact yolunun deney klasörü içinde kalmasını kontrol et."""
    if not isinstance(filename, str) or not filename:
        raise ValueError("Artifact dosya adı geçersiz.")

    candidate = (directory / filename).resolve()

    if candidate.parent != directory:
        raise ValueError("Artifact dosyası doğrudan deney klasöründe olmalı.")

    if not candidate.is_file():
        raise FileNotFoundError(f"Artifact dosyası bulunamadı: {candidate}")

    return candidate


def load_artifacts(run_directory: str | Path) -> LoadedArtifacts:
    """Kendi ürettiğimiz yerel eğitim çıktısını CPU üzerinde yükle.

    Bu işlev bütünlük veya dijital imza doğrulaması yapmaz.
    Yalnızca güvendiğimiz yerel deney çıktıları için kullanılmalıdır.
    """
    directory = Path(run_directory).resolve()
    report_path = directory / "report.json"

    with report_path.open(encoding="utf-8") as handle:
        report = json.load(handle)

    if not isinstance(report, dict):
        raise ValueError("Deney raporu bir JSON nesnesi olmalıdır.")

    if type(report.get("format_version")) is not int:
        raise ValueError("Rapor sürümü tam sayı olmalıdır.")

    if report["format_version"] != 1:
        raise ValueError("Desteklenmeyen rapor sürümü.")

    if report.get("status") != "completed":
        raise ValueError("Deney tamamlanmış olarak işaretlenmemiş.")

    if report.get("model_type") != "TabularMLP":
        raise ValueError("Desteklenmeyen model türü.")

    config = report.get("model_config")
    files = report.get("artifacts")
    feature_names = report.get("feature_names")

    if not isinstance(config, dict) or not isinstance(files, dict):
        raise ValueError("Model veya artifact ayarları eksik.")

    expected_config = {
        "numerical_features",
        "categorical_cardinalities",
        "embedding_dims",
        "hidden_dims",
    }
    if set(config) != expected_config:
        raise ValueError("Model ayarlarının alanları geçersiz.")

    if not isinstance(feature_names, list):
        raise ValueError("Sayısal özellik adları liste olmalıdır.")

    weights_path = _resolve_local_file(directory, files.get("weights"))
    preprocessing_path = _resolve_local_file(
        directory,
        files.get("preprocessing"),
    )

    scaler = StreamingStandardizer.load(
        preprocessing_path,
        expected_feature_names=feature_names,
    )

    model = TabularMLP(**config)

    if len(feature_names) != model.numerical_features:
        raise ValueError("Model ile ön işleme özellik sayısı eşleşmiyor.")

    # Yalnızca ağırlıkları yükle. Bu seçenek, dosyayı bütünüyle
    # güvenilir hâle getiren bir güvenlik garantisi değildir.
    state = torch.load(
        weights_path,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state, strict=True)
    model.eval()

    for parameter in model.parameters():
        if not torch.isfinite(parameter).all().item():
            raise ValueError("Model ağırlıklarında sonlu olmayan değer var.")

    return LoadedArtifacts(model=model, scaler=scaler, report=report)

def load_verified_artifacts(
    run_directory: str | Path,
) -> LoadedArtifacts:
    """Manifestle eşleşen yerel MLP çıktısını yükle.

    Eksik manifest veya değişmiş dosyada yükleme durdurulur.

    Bu kontrol, manifestin güvenilir bir referans olduğunu varsayar.
    Kontrol ve yükleme sırasında klasör başka işlemlerce değiştirilmemeli.
    """
    directory = Path(run_directory).resolve()
    manifest_path = directory / "integrity_manifest.json"

    if not manifest_path.is_file():
        raise IntegrityError("Model yüklemek için bütünlük manifesti gerekli.")

    with manifest_path.open(encoding="utf-8") as handle:
        manifest = json.load(handle)

    verify_manifest(
        directory,
        manifest,
        expected_files=[
            "model_state.pt",
            "preprocessing.json",
            "report.json",
        ],
    )

    # Raporun, kontrol edilen dosyalardan farklı dosyalara
    # yönlendirme yapmadığından emin ol.
    with (directory / "report.json").open(encoding="utf-8") as handle:
        report = json.load(handle)

    expected_artifacts = {
        "weights": "model_state.pt",
        "preprocessing": "preprocessing.json",
    }

    if (
        not isinstance(report, dict)
        or report.get("artifacts") != expected_artifacts
    ):
        raise IntegrityError(
            "Rapor, bütünlüğü kontrol edilen artifact dosyalarını kullanmalı."
        )

    return load_artifacts(directory)