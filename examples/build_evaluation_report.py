"""Kayitli model icin validation ve test degerlendirme raporunu olustur.

Sonuc artifacts/reports/<model>/evaluation_report.json dosyasina yazilir ve
modelin manifest SHA-256 ozetine baglanir. Var olan rapor degistirilmez.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch

from core_engine.data_pipeline.dataset import SyntheticParquetDataset
from core_engine.data_pipeline.splitting import SplitConfig
from core_engine.features.prepared_batches import prepared_batches
from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.evaluation_report import split_metrics, write_report
from core_engine.ml_engine.registry import manifest_sha256
from core_engine.ml_engine.run_outputs import split_outputs
from core_engine.security.integrity import IntegrityError, sha256_file


def _collect(loaded, data_path: Path, split_config: SplitConfig, split: str):
    dataset = SyntheticParquetDataset(data_path, split=split, split_config=split_config)
    probabilities: list[float] = []
    targets: list[int] = []
    groups: list[int] = []
    with torch.inference_mode():
        for batch in prepared_batches(dataset, loaded.scaler):
            logits = loaded.model(batch["numerical"], batch["categorical"])
            probabilities.extend(torch.sigmoid(logits).tolist())
            targets.extend(int(t) for t in batch["target"].tolist())
            groups.extend(int(c) for c in batch["categorical"].reshape(-1).tolist())
    return probabilities, targets, groups


def _schema_splits(loaded) -> tuple[dict, str]:
    """Metrics for a schema-trained run; fairness over its sensitive columns."""
    sensitive = [c.name for c in loaded.schema.sensitive_columns]
    if not sensitive:
        raise ValueError("Schema has no sensitive column for the fairness group.")
    outputs = {
        name: {column: split_outputs(loaded, name, group_column=column)
               for column in sensitive}
        for name in ("validation", "test")
    }

    def smallest_group(column: str) -> int:
        return min(
            min(Counter(outputs[name][column].groups).values())
            for name in outputs
        )

    # Fairness group: the sensitive column whose smallest group is largest,
    # so the gap is not driven by a handful of records.
    group = max(sensitive, key=smallest_group)
    splits = {}
    for name, by_column in outputs.items():
        out = by_column[group]
        probabilities = torch.sigmoid(torch.from_numpy(out.logits)).tolist()
        slices = {column: by_column[column].groups for column in sensitive}
        splits[name] = split_metrics(
            probabilities, out.targets.tolist(), out.groups,
            group_name=group, slices=slices,
        )
    return splits, group


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, default=Path("artifacts/reports"))
    args = parser.parse_args(argv)

    run_dir = args.run_dir.resolve()
    loaded = load_verified_artifacts(run_dir)
    report = loaded.report
    if loaded.schema is not None:
        splits, group = _schema_splits(loaded)
        path = write_report(args.out_root / run_dir.name, manifest_sha256(run_dir), splits)
        _print(splits, f"fairness group: {group}")
        print(f"Yazildi: {path}")
        return
    data_path = Path(report["data_path"]).resolve()
    expected = report["preprocessing_provenance"]["source"]["sha256"]
    if sha256_file(data_path) != expected:
        raise IntegrityError("Veri dosyasi modelin egitim kaynagiyla eslesmiyor.")
    split_config = SplitConfig(**report["split_config"])

    loaded.model.eval()
    splits = {
        name: split_metrics(*_collect(loaded, data_path, split_config, name))
        for name in ("validation", "test")
    }
    path = write_report(args.out_root / run_dir.name, manifest_sha256(run_dir), splits)
    _print(splits)
    print(f"Yazildi: {path}")


def _print(splits: dict, note: str | None = None) -> None:
    if note:
        print(note)
    print("bolum        kayit   ROC-AUC  PR-AUC  Brier   ECE    DP     EO")
    for name, m in splits.items():
        fair = m["fairness"]
        eo = fair["equalized_odds_gap"]
        print(
            f"{name:10s} {m['count']:7d}   {m['roc_auc']:.3f}   {m['pr_auc']:.3f}"
            f"   {m['brier']:.3f}  {m['ece']:.3f}  {fair['demographic_parity_gap']:.3f}"
            f"  {'-' if eo is None else f'{eo:.3f}'}"
        )
    for name in ("validation", "test"):
        points = {p["abstain_margin"]: p for p in splits[name]["abstention"]}
        for margin in (0.1, 0.3):
            p = points[margin]
            acc = "-" if p["accuracy"] is None else f"{p['accuracy']:.3f}"
            print(f"{name} kacinma {margin}: kapsama {p['coverage']:.3f} dogruluk {acc}")


if __name__ == "__main__":
    main()