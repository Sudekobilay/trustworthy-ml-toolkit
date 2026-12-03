"""Kayıtlı model için kategori grupları arasında fairness farklarını yazdır.

Not: Sentetik veri setindeki kategori bir demografik özellik değildir; örnek
gösterim amacıyla grup olarak kullanılır. Şemalı modellerde grup varsayılan
olarak şemanın ilk sensitive sütunudur (--group-column ile seçilebilir).
Bölüm eğitimdeki ayrımla aynıdır (grup ayrımı dahil). Varsayılan validation.
Hiçbir dosya yazılmaz, model değiştirilmez.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.fairness import fairness_report
from core_engine.ml_engine.run_outputs import split_outputs


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def _default_group(loaded) -> str:
    if loaded.schema is None:
        return "category_id"
    sensitive = [c.name for c in loaded.schema.columns if c.role == "sensitive"]
    if not sensitive:
        raise ValueError("Schema has no sensitive column; pass --group-column.")
    return sensitive[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--group-column", default=None)
    parser.add_argument("--min-group-size", type=int, default=30)
    args = parser.parse_args(argv)

    loaded = load_verified_artifacts(args.run_dir.resolve())
    group = args.group_column or _default_group(loaded)
    # split_outputs verifies the data hash and uses the training split
    # (including a group split recorded as split_group_column).
    outputs = split_outputs(loaded, args.split, group_column=group)
    predictions = [int(v) for v in (outputs.logits >= 0).tolist()]
    targets = [int(t) for t in outputs.targets.tolist()]
    categories = list(outputs.groups or [])

    result = fairness_report(
        categories, predictions, targets, min_group_size=args.min_group_size
    )
    print(f"Bölüm: {args.split}  grup: {group}  kayıt: {len(targets)}")
    print("grup    kayıt   seçilme   FPR     FNR")
    for row in result.groups:
        print(
            f"{row.group!s:6s} {row.count:6d}   {result.selection_rates[row.group]:.3f}"
            f"   {_fmt(row.false_positive_rate)}   {_fmt(row.false_negative_rate)}"
        )
    print()
    print(f"Demografik eşitlik farkı : {result.demographic_parity_gap:.3f}")
    print(f"FPR farkı                : {_fmt(result.false_positive_rate_gap)}")
    print(f"FNR farkı                : {_fmt(result.false_negative_rate_gap)}")
    print(f"Eşitlenmiş olasılık farkı: {_fmt(result.equalized_odds_gap)}")
    if result.excluded_groups:
        print("Küçük olduğu için hariç:", result.excluded_groups)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
