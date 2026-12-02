"""Parçalı sentetik veri üretimi ve Snappy Parquet çıktısı."""

from __future__ import annotations

import argparse
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# Açık şema: Bütün parçalar aynı sütunları ve tipleri kullanır.
SYNTHETIC_SCHEMA = pa.schema(
    [
        pa.field("record_id", pa.int64(), nullable=False),
        pa.field("feature_1", pa.float32(), nullable=False),
        pa.field("feature_2", pa.float32(), nullable=False),
        pa.field("category_id", pa.int64(), nullable=False),
        pa.field("target", pa.int64(), nullable=False),
    ],
    metadata={
        b"schema_version": b"1.0",
        b"dataset_kind": b"synthetic_binary_classification",
    },
)


@dataclass(frozen=True)
class BuilderConfig:
    """Üretim ayarları; oluşturulduktan sonra değiştirilemez."""

    output_path: Path
    rows: int = 100_000
    batch_size: int = 10_000
    seed: int = 42

    def __post_init__(self) -> None:
        """Geçersiz ayarları veri üretmeden önce reddet."""
        for name in ("rows", "batch_size", "seed"):
            value = getattr(self, name)

            # bool, Python'da int alt sınıfıdır; burada kabul etmiyoruz.
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} tam sayı olmalıdır.")

        if self.rows <= 0:
            raise ValueError("rows sıfırdan büyük olmalıdır.")

        if self.batch_size <= 0:
            raise ValueError("batch_size sıfırdan büyük olmalıdır.")

        if self.seed < 0:
            raise ValueError("seed negatif olamaz.")


def generate_batch(
    rng: np.random.Generator,
    start_id: int,
    size: int,
) -> pa.Table:
    """Özellikleri ve bunlara bağlı olasılıksal hedefi üret."""
    feature_1 = rng.normal(0.0, 1.0, size).astype(np.float32)
    feature_2 = rng.normal(0.0, 1.0, size).astype(np.float32)
    category_id = rng.integers(0, 4, size=size, dtype=np.int64)

    # Hesaplamada float64, depolamada float32 kullanıyoruz.
    logits = (
        1.5 * feature_1.astype(np.float64)
        - 0.8 * feature_2.astype(np.float64)
        + 0.4 * category_id
        - 0.5
    )

    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -40, 40)))

    # Aynı özellikler daima aynı etiketi vermek zorunda değildir.
    target = (rng.random(size) < probabilities).astype(np.int64)

    return pa.Table.from_pydict(
        {
            "record_id": np.arange(start_id, start_id + size, dtype=np.int64),
            "feature_1": feature_1,
            "feature_2": feature_2,
            "category_id": category_id,
            "target": target,
        },
        schema=SYNTHETIC_SCHEMA,
    )


def build_parquet(config: BuilderConfig) -> Path:
    """Veriyi sınırlı büyüklükte parçalarla üretip dosyaya kaydet.

    Aynı seed, satır sayısı ve batch boyutu aynı veri değerlerini üretir.
    Batch boyutu değişirse rastgele sayı tüketim sırası da değişebilir.

    Çıktı önce geçici dosyada tamamlanır; başarılı olursa hedefe taşınır.
    Bu sürümde mevcut hedef dosyanın üzerine yazılmaz.
    """
    output_path = Path(config.output_path)

    if output_path.exists():
        raise FileExistsError(f"Çıktı zaten var: {output_path}")

    if not pa.Codec.is_available("snappy"):
        raise RuntimeError("Bu PyArrow kurulumunda Snappy desteği yok.")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Hedefle aynı klasörde olması, dosyanın aynı dosya sisteminde
    # tamamlanıp taşınmasını sağlar.
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)

    rng = np.random.default_rng(config.seed)

    try:
        with pq.ParquetWriter(
            temporary_path,
            schema=SYNTHETIC_SCHEMA,
            compression="snappy",
        ) as writer:
            for start in range(0, config.rows, config.batch_size):
                size = min(config.batch_size, config.rows - start)
                table = generate_batch(rng, start_id=start, size=size)

                # Her parça bir Parquet row group olarak yazılır.
                writer.write_table(table, row_group_size=size)

        # Dosya oluşturulurken hedefin başka bir işlem tarafından
        # oluşturulmuş olması durumunu da kontrol et.
        if output_path.exists():
            raise FileExistsError(f"Çıktı zaten var: {output_path}")

        temporary_path.rename(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    return output_path


def build_parquet_with_manifest(config: BuilderConfig) -> Path:
    """build_parquet + schema.json + dataset_manifest.json next to the file.

    Parquet bytes are identical to :func:`build_parquet`.
    """
    from core_engine.data_pipeline.ingest import (
        MANIFEST_FILE,
        SCHEMA_FILE,
        write_dataset_manifest,
    )
    from core_engine.data_pipeline.schema import synthetic_schema

    directory = Path(config.output_path).parent
    for name in (SCHEMA_FILE, MANIFEST_FILE):
        if (directory / name).exists():
            raise FileExistsError(f"Çıktı zaten var: {directory / name}")

    result = build_parquet(config)
    schema = synthetic_schema()
    schema.save(directory / SCHEMA_FILE)
    write_dataset_manifest(directory, result.name, schema, quality=None)
    return result


def main() -> None:
    """Komut satırından veri üret."""
    parser = argparse.ArgumentParser(
        description="Sentetik sınıflandırma verisini Parquet olarak üret."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/synthetic_v1.parquet"),
    )
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--with-manifest",
        action="store_true",
        help="schema.json ve dataset_manifest.json da yaz.",
    )
    args = parser.parse_args()

    try:
        config = BuilderConfig(
            output_path=args.output,
            rows=args.rows,
            batch_size=args.batch_size,
            seed=args.seed,
        )
        builder = build_parquet_with_manifest if args.with_manifest else build_parquet
        result = builder(config)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))

    print(f"Dosya oluşturuldu: {result}")
    print(f"Kayıt sayısı: {config.rows:,}")
    print(f"Parça boyutu: {config.batch_size:,}")
    print(f"Seed: {config.seed}")


if __name__ == "__main__":
    main()