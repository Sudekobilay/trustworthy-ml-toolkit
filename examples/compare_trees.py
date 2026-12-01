"""Agac modellerini kayitli MLP ile ayni validation bolumunde karsilastir.

Agaclar train bolumunde egitilir. Hicbir dosya yazilmaz; test bolumu kullanilmaz.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.features.prepared_batches import prepared_batches
from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.calibration import brier_score
from core_engine.ml_engine.ranking_metrics import average_precision, roc_auc
from core_engine.ml_engine.tree_baselines import batches_to_arrays, build_tree_models
from core_engine.security.integrity import IntegrityError, sha256_file


def _report(name: str, probabilities: list[float], targets: list[int]) -> None:
    brier = brier_score(np.asarray(probabilities), np.asarray(targets))
    print(
        f"{name:14s} ROC-AUC={roc_auc(probabilities, targets):.4f} "
        f"PR-AUC={average_precision(probabilities, targets):.4f} "
        f"Brier={brier:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    loaded = load_verified_artifacts(args.run_dir.resolve())
    report = loaded.report
    data_path = Path(report["data_path"]).resolve()
    expected = report["preprocessing_provenance"]["source"]["sha256"]
    if sha256_file(data_path) != expected:
        raise IntegrityError("Veri dosyasi modelin egitim kaynagiyla eslesmiyor.")
    split_config = SplitConfig(**report["split_config"])

    def dataset(split: str) -> SyntheticParquetDataset:
        return SyntheticParquetDataset(data_path, split=split, split_config=split_config)

    train_x, train_y = batches_to_arrays(dataset("train"))
    valid_x, valid_y = batches_to_arrays(dataset("validation"))
    targets = [int(t) for t in valid_y]
    print(f"train: {len(train_y)}  validation: {len(targets)}  pozitif orani: {np.mean(valid_y):.4f}")

    mlp_probabilities: list[float] = []
    loaded.model.eval()
    with torch.inference_mode():
        for batch in prepared_batches(dataset("validation"), loaded.scaler):
            logits = loaded.model(batch["numerical"], batch["categorical"])
            mlp_probabilities.extend(torch.sigmoid(logits).tolist())
    _report("mlp (kayitli)", mlp_probabilities, targets)

    for name, model in build_tree_models(seed=42).items():
        model.fit(train_x, train_y)
        _report(name, model.predict_proba(valid_x)[:, 1].tolist(), targets)
        train_auc = roc_auc(model.predict_proba(train_x)[:, 1].tolist(), [int(t) for t in train_y])
        print(f"{'':14s} train ROC-AUC={train_auc:.4f} (buyuk fark = asiri uyum)")

    print("Hicbir dosya yazilmadi. Test bolumu kullanilmadi.")


if __name__ == "__main__":
    main()