"""Tahmin kayitlarini validation referansiyla karsilastiran drift raporu.

Veritabani salt okunur acilir; hicbir dosya veya kayit yazilmaz.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import torch

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.features.prepared_batches import prepared_batches
from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.drift import flag_rate_change, psi, psi_level
from core_engine.security.integrity import IntegrityError, sha256_file
from core_engine.security.ood_bundle import load_bound_ood

MIN_RECORDS = 100


def _reference(run_dir: Path, ood_dir: Path) -> tuple[list[float], list[float], list[bool]]:
    loaded = load_verified_artifacts(run_dir)
    ood = load_bound_ood(ood_dir, run_dir)
    report = loaded.report
    data_path = Path(report["data_path"]).resolve()
    if sha256_file(data_path) != report["preprocessing_provenance"]["source"]["sha256"]:
        raise IntegrityError("Veri dosyasi modelin egitim kaynagiyla eslesmiyor.")
    split_config = SplitConfig(**report["split_config"])

    def validation() -> SyntheticParquetDataset:
        return SyntheticParquetDataset(data_path, split="validation", split_config=split_config)

    probabilities: list[float] = []
    loaded.model.eval()
    with torch.inference_mode():
        for batch in prepared_batches(validation(), loaded.scaler):
            logits = loaded.model(batch["numerical"], batch["categorical"])
            probabilities.extend(torch.sigmoid(logits).tolist())
    scores: list[float] = []
    flags: list[bool] = []
    for batch in validation():
        batch_scores = ood.detector.score_samples(batch["numerical"].numpy())
        scores.extend(float(s) for s in batch_scores)
        flags.extend(bool(f) for f in ood.policy.flag(batch_scores))
    return probabilities, scores, flags


def _current(db: Path, last: int) -> tuple[list[float], list[float], list[bool], int]:
    uri = f"file:{db.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        rows = connection.execute(
            "SELECT t.probabilities, o.scores, o.flagged "
            "FROM prediction_traces t LEFT JOIN prediction_ood_evaluations o "
            "ON o.request_id = t.request_id "
            "ORDER BY t.created_at_utc DESC LIMIT ?",
            (last,),
        ).fetchall()
    probabilities: list[float] = []
    scores: list[float] = []
    flags: list[bool] = []
    for probs, ood_scores, ood_flags in rows:
        probabilities.extend(json.loads(probs))
        if ood_scores is not None:
            scores.extend(json.loads(ood_scores))
            flags.extend(bool(f) for f in json.loads(ood_flags))
    return probabilities, scores, flags, len(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--ood-dir", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--last", type=int, default=500)
    args = parser.parse_args()

    ref_probs, ref_scores, ref_flags = _reference(args.run_dir.resolve(), args.ood_dir.resolve())
    cur_probs, cur_scores, cur_flags, requests = _current(args.db, args.last)
    print(f"Referans (validation): {len(ref_probs)} kayit")
    print(f"Guncel: son {requests} istek, {len(cur_probs)} tahmin, {len(cur_scores)} OOD skoru")
    if len(cur_probs) < MIN_RECORDS:
        print(f"UYARI: {MIN_RECORDS} kayittan az; PSI guvenilir degil.")
    if cur_probs:
        value = psi(ref_probs, cur_probs)
        print(f"Olasilik PSI : {value:.4f} ({psi_level(value)})")
    if cur_scores:
        value = psi(ref_scores, cur_scores)
        print(f"OOD skor PSI : {value:.4f} ({psi_level(value)})")
        rates = flag_rate_change(ref_flags, cur_flags)
        print(
            f"OOD bayrak orani: referans {rates['reference_rate']:.3f} "
            f"-> guncel {rates['current_rate']:.3f}"
        )
    print("Hicbir dosya veya kayit yazilmadi.")


if __name__ == "__main__":
    main()