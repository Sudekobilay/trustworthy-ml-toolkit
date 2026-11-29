"""Sabit baseline, lojistik regresyon ve MLP'yi aynı ölçütlerle karşılaştır.

Kaydedilmiş MLP paketini ve compare_logistic.py çıktısını kullanır; yeniden
eğitim yapmaz. Varsayılan bölüm validation'dır. Hiçbir dosya yazılmaz.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.features.prepared_batches import prepared_batches
from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.baselines import (
    ConstantBinaryModel,
    TabularLogisticRegression,
)
from core_engine.ml_engine.calibration import (
    brier_score,
    expected_calibration_error,
)
from core_engine.ml_engine.fairness import fairness_report
from core_engine.ml_engine.ranking_metrics import average_precision, roc_auc
from core_engine.security.integrity import IntegrityError, sha256_file


def _collect(model: nn.Module, batches) -> tuple[list[float], list[int], list[int]]:
    probabilities: list[float] = []
    targets: list[int] = []
    categories: list[int] = []
    model.eval()
    with torch.inference_mode():
        for batch in batches:
            logits = model(batch["numerical"], batch["categorical"])
            probabilities.extend(torch.sigmoid(logits).tolist())
            targets.extend(int(t) for t in batch["target"].tolist())
            categories.extend(int(c) for c in batch["categorical"].reshape(-1).tolist())
    return probabilities, targets, categories


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--comparison-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()

    run_directory = args.run_dir.resolve()
    comparison_directory = args.comparison_dir.resolve()
    loaded = load_verified_artifacts(run_directory)
    report = loaded.report

    comparison = json.loads(
        (comparison_directory / "comparison.json").read_text(encoding="utf-8")
    )
    # Windows ve Linux yollarını aynı şekilde ayır.
    source_name = re.split(r"[\\/]", comparison["source_mlp_run"])[-1]
    if source_name != run_directory.name:
        raise IntegrityError("Lojistik model bu MLP paketiyle eğitilmemiş.")
    if comparison["split_config"] != report["split_config"]:
        raise IntegrityError("Lojistik modelin veri bölme ayarı farklı.")

    data_path = Path(report["data_path"]).resolve()
    expected = report["preprocessing_provenance"]["source"]["sha256"]
    if sha256_file(data_path) != expected:
        raise IntegrityError("Veri dosyası modelin eğitim kaynağıyla eşleşmiyor.")

    config = SplitConfig(**report["split_config"])
    training = SyntheticParquetDataset(data_path, split="train", split_config=config)
    evaluation = SyntheticParquetDataset(
        data_path, split=args.split, split_config=config
    )

    constant = ConstantBinaryModel.from_targets(b["target"] for b in training)
    logistic = TabularLogisticRegression(**comparison["logistic_config"])
    logistic.load_state_dict(
        torch.load(
            comparison_directory / "logistic_state.pt",
            map_location="cpu",
            weights_only=True,
        )
    )

    print(f"Bölüm: {args.split}")
    print("model      param   doğruluk  ROC-AUC  PR-AUC   ECE     Brier   EO farkı")
    for name, model in (
        ("constant", constant),
        ("logistic", logistic),
        ("mlp", loaded.model),
    ):
        probabilities, targets, categories = _collect(
            model, prepared_batches(evaluation, loaded.scaler)
        )
        p = np.asarray(probabilities, dtype=np.float64)
        y = np.asarray(targets, dtype=np.float64)
        predictions = [int(v >= 0.5) for v in probabilities]
        accuracy = float(np.mean((p >= 0.5) == (y == 1)))
        fairness = fairness_report(categories, predictions, targets)
        eo = fairness.equalized_odds_gap
        parameters = sum(t.numel() for t in model.parameters())
        print(
            f"{name:9s} {parameters:6d}   {accuracy:.4f}   "
            f"{roc_auc(probabilities, targets):.4f}   "
            f"{average_precision(probabilities, targets):.4f}   "
            f"{expected_calibration_error(p, y):.4f}  {brier_score(p, y):.4f}  "
            f"{'-' if eo is None else f'{eo:.3f}'}"
        )
    print()
    print("EO farkı: kategoriler arası en büyük FPR/FNR farkı (0 = fark yok).")


if __name__ == "__main__":
    main()
