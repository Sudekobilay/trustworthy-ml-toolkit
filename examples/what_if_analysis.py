"""Gerçek model için what-if analizi: bir özellik değişseydi ne olurdu?

Model doğrulanarak yüklenir. Hiçbir dosya yazılmaz.
Örnek: python examples/what_if_analysis.py --run-dir artifacts/runs/<id>
       --feature-1 0.5 --feature-2 -0.5 --category 0 --vary feature_1
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from core_engine.ml_engine.artifacts import load_verified_artifacts
from core_engine.ml_engine.prediction import TabularPredictor
from core_engine.ml_engine.what_if import what_if

CATEGORY_NAME = "category_id"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--feature-1", type=float, default=0.0)
    parser.add_argument("--feature-2", type=float, default=0.0)
    parser.add_argument("--category", type=int, default=0)
    parser.add_argument(
        "--vary", choices=["feature_1", "feature_2", CATEGORY_NAME], default="feature_1"
    )
    args = parser.parse_args()

    names = load_verified_artifacts(args.run_dir).report["feature_names"]
    predictor = TabularPredictor(args.run_dir)

    def predict(numerical, categorical):
        return predictor.predict_proba(numerical, categorical, feature_names=names)

    if args.vary == CATEGORY_NAME:
        values = [0, 1, 2, 3]
    else:
        values = [float(v) for v in np.linspace(-3.0, 3.0, 13)]

    result = what_if(
        predict,
        [args.feature_1, args.feature_2],
        args.category,
        names,
        CATEGORY_NAME,
        args.vary,
        values,
    )
    print(
        f"Kayıt: feature_1={args.feature_1}, feature_2={args.feature_2}, "
        f"kategori={args.category}"
    )
    print(
        f"Orijinal tahmin: {result.original_probability:.3f}  "
        f"({result.feature} = {result.original_value:g})"
    )
    print(f"\n{result.feature:>10s}   olasılık   değişim")
    for point in result.points:
        print(f"{point.value:10.2f}   {point.probability:8.3f}   {point.change:+.3f}")
    print(
        "\nNot: Bu, modelin davranışını gösterir; gerçek dünyada nedensellik kanıtı değildir."
    )


if __name__ == "__main__":
    main()
