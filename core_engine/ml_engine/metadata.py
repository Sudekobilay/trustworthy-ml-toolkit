"""Model, karşılaştırma ve OOD kayıtları için ortak bilgi sözleşmesi.

Üç kayıt türü farklı JSON biçimleriyle yazılmıştır. Bu modül mevcut
dosyaları DEĞİŞTİRMEDEN okur ve ortak alanları tek bir yapıda toplar.
Böylece "bu iki kayıt aynı veri ve aynı ayrımla mı üretildi?" sorusu
tek fonksiyonla cevaplanabilir.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ArtifactKind = Literal["model_run", "comparison", "ood_bundle"]

# Klasörde hangi dosya varsa kaydın türü odur.
_KIND_FILES: dict[str, ArtifactKind] = {
    "report.json": "model_run",
    "comparison.json": "comparison",
    "policy.json": "ood_bundle",
}

_SPLIT_KEYS = {"train_ratio", "validation_ratio", "test_ratio", "seed"}


@dataclass(frozen=True)
class ArtifactMetadata:
    """Her kayıt türünde ortak olan bilgiler."""

    kind: ArtifactKind
    artifact_id: str
    format_version: int
    feature_names: tuple[str, ...]
    split_config: dict[str, float | int]
    # Eğitim verisinin SHA-256 özeti. Kayıt bunu tutmuyorsa None.
    source_sha256: str | None
    test_evaluated: bool


def _source_hash(kind: ArtifactKind, record: dict) -> str | None:
    """Veri kaynağı özeti her türde farklı yerde durur."""
    if kind == "ood_bundle":
        value = record.get("source_sha256")
    elif kind == "model_run":
        provenance = record.get("preprocessing_provenance")
        source = provenance.get("source") if isinstance(provenance, dict) else None
        value = source.get("sha256") if isinstance(source, dict) else None
    else:
        # Karşılaştırma kaydı veriyi değil, kaynak modeli yol ile anar.
        value = None

    return value if isinstance(value, str) and value else None


def read_artifact_metadata(directory: str | Path) -> ArtifactMetadata:
    """Klasördeki kaydı okuyup ortak biçime çevir; dosyaya yazmaz."""
    root = Path(directory)
    found = [name for name in _KIND_FILES if (root / name).is_file()]

    if len(found) != 1:
        raise ValueError(
            "Klasörde tam olarak bir kayıt dosyası olmalı: "
            f"{sorted(_KIND_FILES)}; bulunan: {found}"
        )

    kind = _KIND_FILES[found[0]]
    with (root / found[0]).open(encoding="utf-8") as handle:
        record = json.load(handle)

    if not isinstance(record, dict):
        raise ValueError("Kayıt dosyası bir JSON nesnesi olmalı.")

    version = record.get("format_version")
    if type(version) is not int or version < 1:
        raise ValueError("format_version pozitif tam sayı olmalı.")

    names = record.get("feature_names")
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name for name in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("feature_names boş olmayan, tekrarsız metin listesi olmalı.")

    split = record.get("split_config")
    if not isinstance(split, dict) or set(split) != _SPLIT_KEYS:
        raise ValueError(f"split_config alanları {sorted(_SPLIT_KEYS)} olmalı.")

    test_evaluated = record.get("test_evaluated")
    if type(test_evaluated) is not bool:
        raise ValueError("test_evaluated bool olmalı.")

    return ArtifactMetadata(
        kind=kind,
        artifact_id=root.name,
        format_version=version,
        feature_names=tuple(names),
        split_config=dict(split),
        source_sha256=_source_hash(kind, record),
        test_evaluated=test_evaluated,
    )


def compatibility_problems(
    first: ArtifactMetadata,
    second: ArtifactMetadata,
) -> list[str]:
    """İki kaydın birlikte kullanılmasını engelleyen farkları listele.

    Boş liste uyumlu demektir. Veri özeti yalnızca iki kayıtta da
    biliniyorsa karşılaştırılır.
    """
    problems = []

    if first.feature_names != second.feature_names:
        problems.append("Özellik adları veya sırası farklı.")

    if first.split_config != second.split_config:
        problems.append("Veri ayrımı (split_config) farklı.")

    if (
        first.source_sha256 is not None
        and second.source_sha256 is not None
        and first.source_sha256 != second.source_sha256
    ):
        problems.append("Eğitim verisinin özeti (source_sha256) farklı.")

    return problems
