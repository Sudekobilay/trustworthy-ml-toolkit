"""Mevcut Parquet dosyasının veri ayrımını özetler."""

from collections import Counter

import pyarrow.parquet as pq

from core_engine.data_pipeline.splitting import RecordSplitter


def main() -> None:
    splitter = RecordSplitter()
    counts: Counter[str] = Counter()

    # Yalnızca kayıt kimliği sütununu, parçalar hâlinde okuyoruz.
    with pq.ParquetFile("data/synthetic_v1.parquet") as parquet_file:
        for batch in parquet_file.iter_batches(
            batch_size=10_000,
            columns=["record_id"],
        ):
            for record_id in batch.column(0).to_pylist():
                counts[splitter.assign(record_id)] += 1

    total = sum(counts.values())

    if total == 0:
        raise ValueError("Veri kümesi boş.")

    print(f"Toplam kayıt: {total}")

    for name in ("train", "validation", "test"):
        count = counts[name]
        print(f"{name}: {count} kayıt (%{100 * count / total:.2f})")

    if any(counts[name] == 0 for name in ("train", "validation", "test")):
        raise ValueError("Veri bölümlerinden en az biri boş.")


if __name__ == "__main__":
    main()