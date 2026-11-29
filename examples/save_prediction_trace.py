"""Gerçek model tahminini kaydet ve depoyu yeniden açarak oku."""

from uuid import uuid4

import numpy as np

from core_engine.ml_engine.prediction import TabularPredictor
from core_engine.tracing.store import PredictionTraceStore


def main() -> None:
    artifact_id = "tabular_abmbsvyz"
    predictor = TabularPredictor(f"artifacts/runs/{artifact_id}")

    probabilities = predictor.predict_proba(
        numerical=np.array([[0.5, -0.5]], dtype=np.float64),
        categorical=np.array([[0]], dtype=np.int64),
        feature_names=["feature_1", "feature_2"],
    ).tolist()

    request_id = str(uuid4())
    database_path = "artifacts/traces/predictions.db"

    store = PredictionTraceStore(database_path)
    try:
        store.save(
            request_id=request_id,
            artifact_id=artifact_id,
            probabilities=probabilities,
            calibrated=False,
        )
    finally:
        store.close()

    reopened = PredictionTraceStore(database_path)
    try:
        trace = reopened.get(request_id)

        if trace is None or trace["probabilities"] != probabilities:
            raise AssertionError("Kaydedilen tahmin geri okunamadı.")

        print("İstek kimliği:", trace["request_id"])
        print("Model paketi:", trace["artifact_id"])
        print("UTC zamanı:", trace["created_at_utc"])
        print("Olasılıklar:", trace["probabilities"])
        print("Depoyu yeniden açma kontrolü: BAŞARILI")
    finally:
        reopened.close()


if __name__ == "__main__":
    main()