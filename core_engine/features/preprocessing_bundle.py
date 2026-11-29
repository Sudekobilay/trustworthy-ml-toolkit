"""Veri kökeni kayıtlı standartlaştırma paketi oluşturma."""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pyarrow.parquet as pq

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.features.standardization import StreamingStandardizer
from core_engine.security.integrity import (
    IntegrityError,
    build_manifest,
    sha256_file,
    verify_manifest,
)

FEATURE_NAMES = ["feature_1", "feature_2"]


def fit_preprocessing_bundle(
    data_path: str | Path,
    output_root: str | Path,
    split_config: SplitConfig | None = None,
    batch_size: int = 1024,
) -> Path:
    """Yalnızca eğitim kayıtlarından öğren ve köken bilgisiyle kaydet.

    Veri dosyası işlem boyunca değiştirilmemelidir.
    Başlangıç ve bitiş özetlerinin eşitliği ayrıca kontrol edilir.
    Bu kontrol dosyanın geçmişteki kaynağını veya hukuki uygunluğunu
    doğrulamaz.
    """
    source = Path(data_path).resolve()
    root = Path(output_root)
    config = split_config if split_config is not None else SplitConfig()

    source_hash = sha256_file(source)

    with pq.ParquetFile(source) as parquet_file:
        source_rows = parquet_file.metadata.num_rows
        source_schema = str(parquet_file.schema_arrow)

    training = SyntheticParquetDataset(
        source,
        batch_size=batch_size,
        split="train",
        split_config=config,
    )

    scaler = StreamingStandardizer().fit(
        batch["numerical"].numpy() for batch in training
    )

    if sha256_file(source) != source_hash:
        raise ValueError("Veri dosyası ön işleme sırasında değişti.")

    # Paket için ayrı klasör oluştur. Bir hata olursa yalnızca
    # bu işlemde oluşturulan klasör temizlenir.
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="preprocessing_", dir=root))

    try:
        scaler.save(
            directory / "standardizer.json",
            feature_names=FEATURE_NAMES,
        )

        provenance = {
            "format_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "operation": "fit_standardizer",
            "fit_split": "train",
            "feature_names": FEATURE_NAMES,
            "split_config": asdict(config),
            "split_algorithm": "record-split-v1",
            "reader_batch_size": batch_size,
            "training_samples": scaler.n_samples_seen_,
            "source": {
                "path_at_fit": str(source),
                "sha256": source_hash,
                "rows": source_rows,
                "schema": source_schema,
            },
            "versions": {
                "project": version("trustworthy-ml-toolkit"),
                "numpy": version("numpy"),
                "pyarrow": version("pyarrow"),
                "torch": version("torch"),
            },
        }

        (directory / "provenance.json").write_text(
            json.dumps(
                provenance,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )

        manifest = build_manifest(
            directory,
            ["standardizer.json", "provenance.json"],
        )
        (directory / "integrity_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )
    except BaseException:
        shutil.rmtree(directory)
        raise

    return directory
def load_preprocessing_bundle(
    bundle_directory: str | Path,
    data_path: str | Path,
    split_config: SplitConfig,
) -> StreamingStandardizer:
    """Veri ve ayrım ayarları eşleşiyorsa ön işlemeyi yükle.

    Manifestin güvenilir referans olduğu ve dosyaların kontrol sırasında
    değiştirilmediği varsayılır. Kaynak dosyanın yolu değişebilir;
    eşleşme dosya içeriğinin özeti üzerinden yapılır.
    """
    directory = Path(bundle_directory).resolve()

    with (directory / "integrity_manifest.json").open(
        encoding="utf-8"
    ) as handle:
        manifest = json.load(handle)

    verify_manifest(
        directory,
        manifest,
        expected_files=["standardizer.json", "provenance.json"],
    )

    with (directory / "provenance.json").open(encoding="utf-8") as handle:
        provenance = json.load(handle)

    if not isinstance(provenance, dict):
        raise ValueError("Köken kaydı bir JSON nesnesi olmalıdır.")

    if (
        type(provenance.get("format_version")) is not int
        or provenance["format_version"] != 1
    ):
        raise ValueError("Desteklenmeyen köken kaydı sürümü.")

    if (
        provenance.get("operation") != "fit_standardizer"
        or provenance.get("fit_split") != "train"
        or provenance.get("split_algorithm") != "record-split-v1"
    ):
        raise ValueError("Ön işleme eğitim bölümünden öğrenilmiş olmalıdır.")

    if provenance.get("feature_names") != FEATURE_NAMES:
        raise ValueError("Özellik isimleri veya sırası eşleşmiyor.")

    if provenance.get("split_config") != asdict(split_config):
        raise ValueError("Veri ayrımı ayarları ön işleme paketiyle eşleşmiyor.")

    source = provenance.get("source")

    if not isinstance(source, dict):
        raise ValueError("Kaynak veri bilgisi eksik.")

    if sha256_file(data_path) != source.get("sha256"):
        raise IntegrityError("Veri dosyası ön işlemenin kaynağıyla eşleşmiyor.")

    scaler = StreamingStandardizer.load(
        directory / "standardizer.json",
        expected_feature_names=FEATURE_NAMES,
    )

    samples = provenance.get("training_samples")

    if type(samples) is not int or samples != scaler.n_samples_seen_:
        raise ValueError("Öğrenilen kayıt sayısı köken kaydıyla eşleşmiyor.")

    return scaler