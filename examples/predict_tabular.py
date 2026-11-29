"""Eğitim yapmadan, kaydedilmiş modelden yeni kayıt tahmini al."""

import argparse
from pathlib import Path

import numpy as np

from core_engine.ml_engine.prediction import TabularPredictor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    predictor = TabularPredictor(args.run_dir)

    # Sayısal değerler hamdır; dönüşümü predictor uygulayacak.
    numerical = np.array(
        [
            [0.5, -0.5],
            [-1.0, 1.0],
            [1.5, -1.0],
        ],
        dtype=np.float32,
    )
    categorical = np.array([[0], [1], [3]], dtype=np.int64)

    probabilities = predictor.predict_proba(
        numerical,
        categorical,
        feature_names=["feature_1", "feature_2"],
    )

    for index, probability in enumerate(probabilities, start=1):
        print(
            f"Kayıt {index}: "
            f"pozitif sınıf olasılığı={float(probability):.4f}"
        )

    print("\nTahminler sentetik örnek modeline aittir.")
    print("Olasılıklar kalibre edilmiş güven ölçüsü değildir.")


if __name__ == "__main__":
    main()