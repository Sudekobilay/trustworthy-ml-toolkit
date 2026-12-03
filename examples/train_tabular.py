"""En iyi doğrulama modelini ve eğitim raporunu kaydeden deney."""

from __future__ import annotations

import argparse
import copy
import json
import tempfile
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch

from core_engine.data_pipeline.dataset import (
    SyntheticParquetDataset,
)
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.features.prepared_batches import prepared_batches
from core_engine.features.preprocessing_bundle import load_preprocessing_bundle
from core_engine.ml_engine.environment import environment_info
from core_engine.ml_engine.lineage import (
    build_lineage,
    compute_split_counts,
    dataset_lineage_from_parquet,
)
from core_engine.ml_engine.models import TabularMLP
from core_engine.ml_engine.training import run_epoch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--preprocessing-dir",
        type=Path,
        required=True,
        help="Veri kökeni kayıtlı ön işleme paketinin klasörü.",
    )
    args = parser.parse_args()
    seed = 42
    epochs = 10
    learning_rate = 0.001
    batch_size = 1024

    torch.manual_seed(seed)

    feature_names = ["feature_1", "feature_2"]
    data_path = Path("data/synthetic_v1.parquet")
    split_config = SplitConfig(seed=seed)

    preprocessing_directory = args.preprocessing_dir.resolve()
    preprocessing_path = preprocessing_directory / "standardizer.json"

    scaler = load_preprocessing_bundle(
        bundle_directory=preprocessing_directory,
        data_path=data_path,
        split_config=split_config,
    )

    preprocessing_provenance = json.loads(
        (preprocessing_directory / "provenance.json").read_text(
            encoding="utf-8"
        )
    )

    print("Ön işleme dosyaları: DOĞRULANDI")
    print("Kaynak veri özeti: EŞLEŞTİ")
    print("Veri ayrımı ayarları: EŞLEŞTİ")

    training = SyntheticParquetDataset(
        data_path,
        batch_size=batch_size,
        split="train",
        split_config=split_config,
    )
    validation = SyntheticParquetDataset(
        data_path,
        batch_size=batch_size,
        split="validation",
        split_config=split_config,
    )

    model_config = {
        "numerical_features": 2,
        "categorical_cardinalities": [4],
        "embedding_dims": [3],
        "hidden_dims": [32, 16],
    }

    model = TabularMLP(**model_config)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    initial = run_epoch(
        model,
        prepared_batches(validation, scaler),
    )

    # Eğitim öncesi model de karşılaştırmaya dahil edilir.
    best_epoch = 0
    best_metrics = initial
    best_state = copy.deepcopy(model.state_dict())

    history: list[dict[str, object]] = []

    print(
        f"Eğitim öncesi | validation_loss={initial.loss:.6f} "
        f"| validation_accuracy={initial.accuracy:.4f}"
    )

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(
            model,
            prepared_batches(training, scaler),
            optimizer,
        )
        validation_metrics = run_epoch(
            model,
            prepared_batches(validation, scaler),
        )

        improved = validation_metrics.loss < best_metrics.loss

        if improved:
            best_epoch = epoch
            best_metrics = validation_metrics

            # Bağımsız kopya gerekli: eğitim devam ederken en iyi
            # ağırlıkların sonraki güncellemelerden etkilenmesini önler.
            best_state = copy.deepcopy(model.state_dict())

        history.append(
            {
                "epoch": epoch,
                "train": asdict(train_metrics),
                "validation": asdict(validation_metrics),
                "improved": improved,
            }
        )

        marker = " *" if improved else ""

        print(
            f"Epoch {epoch:02d} "
            f"| train_loss={train_metrics.loss:.6f} "
            f"| val_loss={validation_metrics.loss:.6f} "
            f"| val_acc={validation_metrics.accuracy:.4f}"
            f"{marker}"
        )

    # Her çalıştırma ayrı klasöre kaydedilir.
    # Böylece önceki deneylerin dosyaları korunur.
    runs_root = Path("artifacts/runs")
    runs_root.mkdir(parents=True, exist_ok=True)
    run_directory = Path(
        tempfile.mkdtemp(prefix="tabular_", dir=runs_root)
    )

    weights_path = run_directory / "model_state.pt"
    preprocessing_copy = run_directory / "preprocessing.json"
    report_path = run_directory / "report.json"

    # Yalnızca state_dict kaydedilir; model nesnesinin tamamı değil.
    torch.save(best_state, weights_path)

    # Modelin kullanacağı ön işleme istatistiklerini aynı deney
    # klasöründe tutarak dış dosyadaki değişikliklerden ayırıyoruz.
    scaler.save(preprocessing_copy, feature_names=feature_names)

    report = {
        "format_version": 1,
        "status": "completed",
        "task": "synthetic_binary_classification",
        "model_type": "TabularMLP",
        "model_config": model_config,
        "feature_names": feature_names,
        "categorical_feature_names": ["category_id"],
        "target_name": "target",
        "training_config": {
            "seed": seed,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "optimizer": "Adam",
            "shuffle": False,
        },
        "split_config": asdict(split_config),
        "data_path": str(data_path),
        "preprocessing_source": str(preprocessing_path),
        "preprocessing_provenance": preprocessing_provenance,
        "selection_metric": "validation_loss",
        "best_epoch": best_epoch,
        "best_validation": asdict(best_metrics),
        "initial_validation": asdict(initial),
        "history": history,
        "artifacts": {
            "weights": weights_path.name,
            "preprocessing": preprocessing_copy.name,
        },
        "versions": {
            "project": version("trustworthy-ml-toolkit"),
            "torch": torch.__version__,
            "numpy": version("numpy"),
            "pyarrow": version("pyarrow"),
        },
        "environment": environment_info(),
        "test_evaluated": False,
    }

    # Veri soy kaydı (lineage) rapora gömülür; check_integrity.py ile
    # oluşturulan manifest bu kaydı da kapsar.
    report["lineage"] = build_lineage(
        report,
        preprocessing_copy,
        dataset_lineage_from_parquet(data_path),
        {
            "algorithm": "record-split-v1",
            "seed": split_config.seed,
            "ratios": [
                split_config.train_ratio,
                split_config.validation_ratio,
                split_config.test_ratio,
            ],
            "group_column": None,
            "record_id": "record_id",
            "splits": compute_split_counts(
                lambda s: SyntheticParquetDataset(
                    data_path,
                    batch_size=batch_size,
                    split=s,  # type: ignore[arg-type]
                    split_config=split_config,
                )
            ),
        },
    )

    # Rapor en son yazılır. Başarısız kayıtta tamamlanmış bir deney
    # raporu bulunmayacağından eksik çıktı ayırt edilebilir.
    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print("\nEn iyi epoch:", best_epoch)
    print(f"En iyi doğrulama kaybı: {best_metrics.loss:.6f}")
    print(f"En iyi doğrulama doğruluğu: {best_metrics.accuracy:.4f}")
    print("Deney klasörü:", run_directory)
    print("Model ağırlıkları:", weights_path)
    print("Ön işleme:", preprocessing_copy)
    print("Rapor:", report_path)
    print("Test bölümü kullanılmadı.")


if __name__ == "__main__":
    main()