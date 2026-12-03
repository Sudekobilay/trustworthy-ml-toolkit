"""Yapılandırılabilir tahmin, OOD uyarısı ve kalıcı kayıt API'si."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal
from uuid import UUID, uuid4

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from core_engine.ml_engine.abstention import AbstentionPolicy
from core_engine.ml_engine.calibration import (
    brier_score,
    expected_calibration_error,
)
from core_engine.ml_engine.calibration_bundle import (
    calibrate_probabilities,
    load_bound_calibration,
)
from core_engine.ml_engine.drift import psi_from_bins, psi_level
from core_engine.ml_engine.drift_reference import load_reference
from core_engine.ml_engine.evaluation_report import load_report
from core_engine.ml_engine.explain import (
    EXACT_METHOD,
    SAMPLED_METHOD,
    explain_record,
)
from core_engine.ml_engine.explain_bundle import load_bound_background
from core_engine.ml_engine.prediction import TabularPredictor
from core_engine.ml_engine.registry import ModelRegistry, RegistryError
from core_engine.ml_engine.shapley import MAX_FEATURES
from core_engine.ml_engine.what_if import what_if
from core_engine.security.ood_bundle import load_bound_ood
from core_engine.security.rate_limit import SlidingWindowLimiter
from core_engine.tracing.store import (
    FeedbackConflictError,
    FeedbackTargetNotFoundError,
    PredictionTraceStore,
)
from fastapi_boilerplate.app.access import (
    require_feedback_access,
    require_prediction_access,
    require_trace_read_access,
)
from fastapi_boilerplate.app.input_contract import SchemaContract, parse_model
from fastapi_boilerplate.app.logging_setup import (
    REQUEST_ID_HEADER,
    accept_request_id,
    configure_logging,
    current_request_id,
    parse_log_level,
)
from fastapi_boilerplate.app.schemas import (
    ExplanationRequest,
    ExplanationResponse,
    FeedbackRequest,
    FeedbackResponse,
    ModelCapabilities,
    ModelInfoResponse,
    OODResponse,
    PredictionRequest,
    PredictionResponse,
    PredictionTraceResponse,
    RecordExplanation,
    SchemaExplanationRequest,
    SchemaPredictionRequest,
    SchemaWhatIfRequest,
    TrustResponse,
    WhatIfPointResponse,
    WhatIfRequest,
    WhatIfResponse,
)
from fastapi_boilerplate.app.settings import AppSettings, parse_cors_origins
from fastapi_boilerplate.app.views import register_read_views

DRIFT_MIN_RECORDS = 100
PERFORMANCE_MIN_RECORDS = 100
# Saklanabilecek girdi alanları (allowlist); başka alan asla yazılmaz.
NUMERICAL_INPUT_FIELDS = ("feature_1", "feature_2")
CATEGORICAL_INPUT_FIELDS = ("category_id",)


def _log_fields(
    request: Request, request_id: str, status_code: int, started: float
) -> dict[str, object]:
    """Log için izin verilen alanlar. Ham path yerine route şablonu
    kullanılır; böylece /predictions/{request_id} gibi dinamik parçalar
    ve sorgu parametreleri loga girmez."""
    route = request.scope.get("route")
    template = getattr(route, "path", None) or "<unmatched>"
    return {
        "request_id": request_id,
        "method": request.method,
        "route": template,
        "status_code": status_code,
        "duration_ms": round((time.perf_counter() - started) * 1000, 2),
    }


async def _json_body(request: Request) -> object:
    """Ham JSON gövdesi; doğrulama yüklü modelin sözleşmesine göre yapılır."""
    raw = await request.body()
    if not raw:
        raise RequestValidationError(
            [{"type": "missing", "loc": ("body",), "msg": "Field required",
              "input": None}]
        )
    try:
        return json.loads(raw)
    except ValueError:
        raise RequestValidationError(
            [{"type": "json_invalid", "loc": ("body", 0),
              "msg": "JSON decode error", "input": {}}]
        ) from None


def _apply_imputation(
    statuses: list[str],
    imputed: list[list[str]] | None,
    max_reliable: int,
) -> list[str]:
    """Downgrade "reliable" to "uncertain" when more than ``max_reliable``
    features of a record were imputed. Other decisions are unchanged."""
    if imputed is None:
        return statuses
    return [
        "uncertain" if status == "reliable" and len(names) > max_reliable else status
        for status, names in zip(statuses, imputed, strict=True)
    ]


def create_app() -> FastAPI:
    """Her uygulama için bağımsız kaynaklar oluştur."""
    logger = configure_logging(parse_log_level(os.environ.get("ML_LOG_LEVEL")))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Ayarları doğrula, kaynakları yükle ve kapanışta temizle."""
        settings = AppSettings.from_env()

        predictor = TabularPredictor(settings.run_directory)

        # Model kimliği: doğrulanan manifestin SHA-256 özeti (OOD ile aynı yöntem).
        # Manifest yoksa (yalnızca sahte modelli testler) None kalır.
        manifest_path = settings.run_directory / "integrity_manifest.json"
        model_sha256 = (
            hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            if manifest_path.is_file()
            else None
        )

        # OOD klasörü yapılandırılmışsa model bağlantısı doğrulanır.
        # Kontrol başarısızsa servis istek kabul etmeye başlamaz.
        ood_bundle = (
            load_bound_ood(
                settings.ood_directory,
                settings.run_directory,
            )
            if settings.ood_directory is not None
            else None
        )

        # Açıklama arka planı isteğe bağlıdır; verilirse modele bağlılığı
        # başlangıçta doğrulanır, başarısızsa servis başlamaz.
        background = (
            load_bound_background(
                settings.explain_directory,
                settings.run_directory,
            )
            if settings.explain_directory is not None
            else None
        )

        # Kalibrasyon isteğe bağlıdır; verilirse modele bağlılığı doğrulanır.
        calibration = (
            load_bound_calibration(
                settings.calibration_directory,
                settings.run_directory,
            )
            if settings.calibration_directory is not None
            else None
        )

        # Degerlendirme raporu isteğe bağlıdır; başka modele aitse servis başlamaz.
        report = (
            load_report(settings.report_directory, settings.run_directory)
            if settings.report_directory is not None
            else None
        )

        # Drift referansı isteğe bağlıdır; başka modele aitse servis başlamaz.
        drift_reference = (
            load_reference(settings.drift_reference_directory, settings.run_directory)
            if settings.drift_reference_directory is not None
            else None
        )

        limiter = SlidingWindowLimiter(
            limit=settings.prediction_limit,
            window_seconds=settings.prediction_window_seconds,
        )
        # Registry tanimliysa yalnizca aktif model ile acilir.
        registry_path = settings.registry_path
        if registry_path:
            active_sha = ModelRegistry(registry_path).active()
            if model_sha256 is None or active_sha != model_sha256:
                raise RuntimeError("Model registry de aktif degil; sunucu acilmadi.")

        store = PredictionTraceStore(settings.trace_database)
        app.state.trust_policy = AbstentionPolicy(
            abstain_margin=settings.abstain_margin,
            reliable_margin=settings.reliable_margin,
        )

        app.state.predictor = predictor
        # Şemalı modelde istek alanları şemadan; eski modelde sabit biçim.
        schema = getattr(predictor, "schema", None)
        app.state.contract = (
            SchemaContract(schema, getattr(predictor, "imputation", None))
            if schema is not None
            else None
        )
        app.state.imputation_max_reliable = settings.imputation_max_reliable
        app.state.runs_root = settings.runs_root
        # Evaluation reports of other runs: <reports root>/<run_id>/ (the
        # layout written by examples/build_evaluation_report.py).
        app.state.report_root = (
            settings.report_directory.parent
            if settings.report_directory is not None
            else None
        )
        app.state.ood_bundle = ood_bundle
        app.state.explain_background = background
        app.state.calibration = calibration
        app.state.evaluation_report = report
        app.state.drift_reference = drift_reference
        app.state.registry_path = registry_path
        app.state.trace_store = store
        app.state.artifact_id = settings.run_directory.name
        app.state.model_sha256 = model_sha256
        app.state.prediction_limiter = limiter
        app.state.store_inputs = settings.store_inputs
        app.state.input_retention_days = settings.input_retention_days

        try:
            yield
        finally:
            app.state.predictor = None
            app.state.contract = None
            app.state.ood_bundle = None
            app.state.explain_background = None
            app.state.calibration = None
            app.state.evaluation_report = None
            app.state.drift_reference = None
            app.state.registry_path = None
            app.state.trace_store = None
            app.state.prediction_limiter = None
            store.close()

    app = FastAPI(
        title="Trustworthy ML Toolkit — Prediction API",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.state.predictor = None
    app.state.contract = None
    app.state.ood_bundle = None
    app.state.explain_background = None
    app.state.calibration = None
    app.state.evaluation_report = None
    app.state.drift_reference = None
    app.state.registry_path = None
    app.state.trace_store = None
    app.state.prediction_limiter = None
    app.state.store_inputs = False
    app.state.input_retention_days = None
    app.state.imputation_max_reliable = 0
    app.state.runs_root = None
    app.state.report_root = None

    def enforce_prediction_limit(
        access: None = Depends(require_prediction_access),
    ) -> None:
        """Erişim kontrolünden geçen isteğin kotasını kontrol et."""
        limiter = app.state.prediction_limiter

        if limiter is None:
            raise HTTPException(
                status_code=503,
                detail="Servis hazır değil.",
            )

        retry_after = limiter.acquire()

        if retry_after is not None:
            raise HTTPException(
                status_code=429,
                detail="Tahmin isteği sınırı aşıldı. Daha sonra tekrar deneyin.",
                headers={
                    "Retry-After": str(max(1, math.ceil(retry_after))),
                },
            )

    @app.middleware("http")
    async def limit_body_size(request: Request, call_next):
        # Buyuk govdeler okunmadan reddedilir (bellek korumasi).
        length = request.headers.get("content-length", "")
        if length.isdigit() and int(length) > 1_000_000:
            return JSONResponse(
                status_code=413, content={"detail": "Istek govdesi cok buyuk."}
            )
        return await call_next(request)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        # En dıştaki middleware: her isteğe kimlik verir, süreyi ölçer ve
        # tek satır log yazar. Beklenmeyen hatalar burada yakalanır; yanıt
        # yine X-Request-ID taşır ve aynı kimlik hata loguna yazılır.
        request_id = accept_request_id(
            request.headers.get(REQUEST_ID_HEADER)
        ) or str(uuid4())
        request.state.request_id = request_id
        token = current_request_id.set(request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as error:
            logger.exception(
                "unhandled_error",
                extra=_log_fields(request, request_id, 500, started)
                | {"error_type": type(error).__name__},
            )
            response = JSONResponse(
                status_code=500,
                content={"detail": "Beklenmeyen sunucu hatası."},
            )
        else:
            level = logging.WARNING if response.status_code >= 500 else logging.INFO
            logger.log(
                level,
                "request",
                extra=_log_fields(request, request_id, response.status_code, started),
            )
        finally:
            current_request_id.reset(token)
        response.headers[REQUEST_ID_HEADER] = request_id
        return response

    @app.get("/health/live")
    def live() -> dict[str, str]:
        """HTTP uygulamasının yanıt verdiğini bildir."""
        return {"status": "alive"}

    @app.get("/health/ready")
    def ready() -> dict[str, str]:
        """Temel kaynakların başlatılmış olduğunu bildir.

        OOD isteğe bağlıdır. Yapılandırıldığında başlangıçta doğrulanır.
        Bu endpoint her çağrıda veritabanı bağlantısını sınamaz.
        """
        if (
            app.state.predictor is None
            or app.state.trace_store is None
            or app.state.prediction_limiter is None
        ):
            raise HTTPException(
                status_code=503,
                detail="Servis hazır değil.",
            )

        return {
            "status": "ready",
            "artifact_id": app.state.artifact_id,
        }

    # Şema alanları eski modellerde yanıta hiç eklenmez (geriye uyumluluk).
    @app.get(
        "/model/info",
        response_model=ModelInfoResponse,
        response_model_exclude_none=True,
    )
    def model_info() -> ModelInfoResponse:
        """Yüklenen modelin temel bilgilerini göster."""
        predictor = app.state.predictor

        if predictor is None:
            raise HTTPException(
                status_code=503,
                detail="Model hazır değil.",
            )

        info = predictor.describe()
        info["calibrated"] = app.state.calibration is not None
        contract = app.state.contract
        if contract is not None:
            info["categorical_features"] = list(contract.categorical_names)
            info["schema_name"] = contract.schema.name
            info["schema_version"] = contract.schema.version
            info["schema_sha256"] = contract.schema.schema_sha256
        lineage = getattr(predictor, "lineage", None)
        if lineage is not None:
            info["lineage"] = lineage
        info["capabilities"] = _capabilities()
        return ModelInfoResponse(artifact_id=app.state.artifact_id, **info)

    def _capabilities() -> ModelCapabilities:
        background = app.state.explain_background
        contract = app.state.contract
        explain_available = background is not None and (
            contract is None
            or (
                list(background.feature_names) == contract.numerical_names
                and list(background.category_names or (background.category_name,))
                == contract.categorical_names
            )
        )
        method = None
        if explain_available:
            players = len(background.feature_names) + len(
                background.category_names or (background.category_name,)
            )
            method = EXACT_METHOD if players <= MAX_FEATURES else SAMPLED_METHOD
        return ModelCapabilities(
            explain_available=explain_available,
            explain_method=method,
            what_if_available=True,
            calibration=app.state.calibration is not None,
            ood=app.state.ood_bundle is not None,
            imputation=contract is not None and contract.imputation is not None,
            evaluation_report=app.state.evaluation_report is not None,
            drift_reference=app.state.drift_reference is not None,
            registry=app.state.registry_path is not None,
        )

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        dependencies=[Depends(enforce_prediction_limit)],
    )
    def predict(body: object = Depends(_json_body)) -> PredictionResponse:
        """Tahmini ve varsa OOD uyarısını üret; tahmini kalıcı kaydet."""
        contract = app.state.contract
        if contract is None:
            payload = parse_model(PredictionRequest, body)
            feature_names = list(NUMERICAL_INPUT_FIELDS)
            numerical = np.array(
                [
                    [getattr(record, name) for name in NUMERICAL_INPUT_FIELDS]
                    for record in payload.records
                ],
                dtype=np.float64,
            )
            categorical = np.array(
                [
                    [getattr(record, name) for name in CATEGORICAL_INPUT_FIELDS]
                    for record in payload.records
                ],
                dtype=np.int64,
            )
            stored_inputs = [
                {
                    "numerical": {
                        name: getattr(record, name) for name in NUMERICAL_INPUT_FIELDS
                    },
                    "categorical": {
                        name: getattr(record, name)
                        for name in CATEGORICAL_INPUT_FIELDS
                    },
                }
                for record in payload.records
            ]
            imputed: list[list[str]] | None = None
        else:
            schema_payload = parse_model(SchemaPredictionRequest, body)
            encoded = contract.encode_records(schema_payload.records)
            feature_names = list(contract.numerical_names)
            numerical = encoded.numerical
            categorical = encoded.categorical
            stored_inputs = encoded.stored
            imputed = encoded.imputed if contract.imputation is not None else None

        predictor = app.state.predictor
        store = app.state.trace_store
        ood_bundle = app.state.ood_bundle

        if predictor is None or store is None:
            raise HTTPException(
                status_code=503,
                detail="Servis hazır değil.",
            )

        # Yanlış sütun sırası bir sunucu yapılandırma problemidir.
        if (
            ood_bundle is not None
            and ood_bundle.feature_names != tuple(feature_names)
        ):
            raise HTTPException(
                status_code=503,
                detail="OOD özellik yapılandırması uyumsuz.",
            )

        ood_result = None

        try:
            if ood_bundle is not None:
                # Detector ham sayısal özelliklerden öğrenildi.
                scores = ood_bundle.detector.score_samples(numerical)
                flags = ood_bundle.policy.flag(scores)

                ood_result = OODResponse(
                    threshold=ood_bundle.policy.threshold,
                    scores=scores.tolist(),
                    flagged=flags.tolist(),
                    bundle_sha256=ood_bundle.bundle_sha256,
                )

            # Uyarı modunda işaretlenen girdiler için de tahmin üretilir.
            probabilities = predictor.predict_proba(
                numerical,
                categorical,
                feature_names=feature_names,
            )
        except (ValueError, TypeError) as error:
            logger.warning(
                "handled_error",
                extra={
                    "request_id": current_request_id.get(),
                    "error_type": type(error).__name__,
                },
            )
            raise HTTPException(
                status_code=422,
                detail="Girdiler model tarafından işlenemedi.",
            ) from error

        # Aynı nesne hem olasılık hem kayıttaki kalibrasyon kimliği için kullanılır.
        calibration = app.state.calibration
        if calibration is not None:
            probabilities = calibrate_probabilities(calibration.scaler, probabilities)

        flagged = (
            ood_result.flagged
            if ood_result is not None
            else [False] * len(probabilities)
        )
        trust = TrustResponse(
            abstain_margin=app.state.trust_policy.abstain_margin,
            reliable_margin=app.state.trust_policy.reliable_margin,
            statuses=_apply_imputation(
                [
                    app.state.trust_policy.decide(float(p), bool(f)).value
                    for p, f in zip(probabilities.tolist(), flagged, strict=True)
                ],
                imputed,
                app.state.imputation_max_reliable,
            ),
        )

        response = PredictionResponse(
            request_id=str(uuid4()),
            artifact_id=app.state.artifact_id,
            probabilities=probabilities.tolist(),
            calibrated=calibration is not None,
            ood=ood_result,
            trust=trust,
            imputed_features=imputed,
        )

        try:
            # Tahmin ve OOD sonucu aynı transaction içinde kaydedilir.
            # OOD kapalıysa yalnızca tahmin kaydı yazılır.
            store.save(
                request_id=response.request_id,
                artifact_id=response.artifact_id,
                probabilities=response.probabilities,
                calibrated=response.calibrated,
                model_sha256=app.state.model_sha256,
                trust=response.trust.model_dump(),
                ood=(
                    None if response.ood is None else response.ood.model_dump()
                ),
                calibration_sha256=(
                    None if calibration is None else calibration.bundle_sha256
                ),
                inputs=stored_inputs if app.state.store_inputs else None,
            )
        except SQLAlchemyError as error:
            logger.warning(
                "handled_error",
                extra={
                    "request_id": current_request_id.get(),
                    "error_type": type(error).__name__,
                },
            )
            raise HTTPException(
                status_code=503,
                detail="Tahmin kaydedilemedi. İstek tamamlanamadı.",
            ) from error

        return response

    @app.post(
        "/what-if",
        response_model=WhatIfResponse,
        dependencies=[Depends(enforce_prediction_limit)],
    )
    def what_if_query(body: object = Depends(_json_body)) -> WhatIfResponse:
        """Bir özellik değişseydi tahmin nasıl değişirdi? (kayıt tutulmaz)"""
        contract = app.state.contract
        if contract is not None:
            return _schema_what_if(contract, parse_model(SchemaWhatIfRequest, body))
        payload = parse_model(WhatIfRequest, body)
        predictor = app.state.predictor
        if predictor is None:
            raise HTTPException(status_code=503, detail="Servis hazır değil.")

        feature_names = list(NUMERICAL_INPUT_FIELDS)
        if payload.feature == "category_id" and any(
            value != int(value) or not 0 <= value <= 3 for value in payload.values
        ):
            raise HTTPException(
                status_code=422,
                detail="category_id değerleri 0-3 arası tam sayı olmalıdır.",
            )
        calibration = app.state.calibration

        def predict(numerical: np.ndarray, categorical: np.ndarray) -> np.ndarray:
            probabilities = predictor.predict_proba(
                numerical, categorical, feature_names=feature_names
            )
            if calibration is not None:
                probabilities = calibrate_probabilities(
                    calibration.scaler, probabilities
                )
            return probabilities

        record = payload.record
        try:
            result = what_if(
                predict,
                [getattr(record, name) for name in NUMERICAL_INPUT_FIELDS],
                record.category_id,
                feature_names,
                CATEGORICAL_INPUT_FIELDS[0],
                payload.feature,
                payload.values,
            )
        except (ValueError, TypeError) as error:
            logger.warning(
                "handled_error",
                extra={
                    "request_id": current_request_id.get(),
                    "error_type": type(error).__name__,
                },
            )
            raise HTTPException(
                status_code=422,
                detail="Girdiler model tarafından işlenemedi.",
            ) from error

        return WhatIfResponse(
            artifact_id=app.state.artifact_id,
            feature=result.feature,
            original_value=result.original_value,
            original_probability=result.original_probability,
            calibrated=calibration is not None,
            points=[
                WhatIfPointResponse(
                    value=point.value,
                    probability=point.probability,
                    change=point.change,
                )
                for point in result.points
            ],
        )

    def _schema_what_if(
        contract: SchemaContract, payload: SchemaWhatIfRequest
    ) -> WhatIfResponse:
        """Şemalı model: özellik ve değerler modelin veri şemasından doğrulanır."""
        predictor = app.state.predictor
        if predictor is None:
            raise HTTPException(status_code=503, detail="Servis hazır değil.")
        numerical, categorical, original_value, imputed = (
            contract.what_if_rows_imputed(
                payload.record, payload.feature, payload.values
            )
        )
        calibration = app.state.calibration
        try:
            probabilities = predictor.predict_proba(
                numerical, categorical, feature_names=contract.numerical_names
            )
            if calibration is not None:
                probabilities = calibrate_probabilities(
                    calibration.scaler, probabilities
                )
        except (ValueError, TypeError) as error:
            logger.warning(
                "handled_error",
                extra={
                    "request_id": current_request_id.get(),
                    "error_type": type(error).__name__,
                },
            )
            raise HTTPException(
                status_code=422,
                detail="Girdiler model tarafından işlenemedi.",
            ) from error
        values = np.asarray(probabilities, dtype=np.float64).reshape(-1)
        original = float(values[0])
        return WhatIfResponse(
            artifact_id=app.state.artifact_id,
            feature=payload.feature,
            original_value=original_value,
            original_probability=original,
            calibrated=calibration is not None,
            points=[
                WhatIfPointResponse(
                    value=value, probability=float(p), change=float(p) - original
                )
                for value, p in zip(payload.values, values[1:], strict=True)
            ],
            imputed_features=imputed if contract.imputation is not None else None,
        )

    @app.post(
        "/explain",
        response_model=ExplanationResponse,
        dependencies=[Depends(enforce_prediction_limit)],
    )
    def explain(body: object = Depends(_json_body)) -> ExplanationResponse:
        """Tahminleri Shapley değerleriyle açıkla; kayıt tutulmaz.

        Oyuncular ORİJİNAL özelliklerdir (her kategorik sütun tek oyuncu).
        En fazla 10 özellikte tam (exact) hesap yapılır; daha fazlasında
        (ör. Adult) tohumlu permütasyon örneklemesi kullanılır ve yanıttaki
        ``method``/``permutations`` alanları bunu belirtir. İstek başına en
        fazla 8 kayıt kabul edilir ve istek tahmin kotasından düşer.
        """
        contract = app.state.contract
        imputed: list[list[str]] | None = None
        if contract is None:
            payload = parse_model(ExplanationRequest, body)
            numerical = np.array(
                [
                    [getattr(record, name) for name in NUMERICAL_INPUT_FIELDS]
                    for record in payload.records
                ],
                dtype=np.float64,
            )
            categorical = np.array(
                [[record.category_id] for record in payload.records],
                dtype=np.int64,
            )
        else:
            encoded = contract.encode_records(
                parse_model(SchemaExplanationRequest, body).records
            )
            numerical = encoded.numerical
            categorical = encoded.categorical
            if contract.imputation is not None:
                imputed = encoded.imputed

        predictor = app.state.predictor
        background = app.state.explain_background
        ood_bundle = app.state.ood_bundle

        if predictor is None:
            raise HTTPException(status_code=503, detail="Servis hazır değil.")

        if background is None:
            raise HTTPException(
                status_code=503,
                detail="Açıklama için arka plan paketi yapılandırılmamış.",
            )

        feature_names = list(background.feature_names)
        category_names = list(background.category_names or (background.category_name,))
        # Şemalı modelde arka plan paketi şemanın sütunlarıyla birebir eşleşmeli.
        if contract is not None and (
            feature_names != contract.numerical_names
            or contract.categorical_names != category_names
        ):
            raise HTTPException(
                status_code=503,
                detail="Açıklama arka planı modelin veri şemasıyla uyumsuz.",
            )
        if categorical.shape[1] != len(category_names):
            raise HTTPException(
                status_code=503,
                detail="Açıklama arka planı modelin veri şemasıyla uyumsuz.",
            )
        bg_categorical = (
            background.categorical
            if background.categorical is not None
            else background.categories[:, None]
        )

        flags: list[bool | None] = [None] * len(numerical)
        if ood_bundle is not None:
            if ood_bundle.feature_names != tuple(feature_names):
                raise HTTPException(
                    status_code=503,
                    detail="OOD özellik yapılandırması uyumsuz.",
                )
            scores = ood_bundle.detector.score_samples(numerical)
            flags = [bool(flag) for flag in ood_bundle.policy.flag(scores)]

        explanations = []
        base_value = 0.0
        method = EXACT_METHOD
        permutations = None
        try:
            for index, (values, codes, flag) in enumerate(
                zip(numerical, categorical, flags, strict=True)
            ):
                result = explain_record(
                    predictor,
                    feature_names,
                    category_names,
                    values,
                    codes,
                    background.numerical,
                    bg_categorical,
                )
                base_value = result.base_value
                method, permutations = result.method, result.permutations
                explanations.append(
                    RecordExplanation(
                        prediction=result.prediction,
                        contributions=result.contributions,
                        ood_flagged=flag,
                        imputed_features=(
                            None if imputed is None else imputed[index]
                        ),
                    )
                )
        except (ValueError, TypeError) as error:
            logger.warning(
                "handled_error",
                extra={
                    "request_id": current_request_id.get(),
                    "error_type": type(error).__name__,
                },
            )
            raise HTTPException(
                status_code=422,
                detail="Girdiler model tarafından işlenemedi.",
            ) from error

        warning = (
            "OOD olarak işaretlenen kayıtların tahmini ve açıklaması "
            "güvenilir değildir."
            if any(flags)
            else None
        )

        return ExplanationResponse(
            artifact_id=app.state.artifact_id,
            method=method,
            permutations=permutations,
            base_value=base_value,
            background_sha256=background.bundle_sha256,
            explanations=explanations,
            warning=warning,
        )

    @app.get(
        "/model/report",
        dependencies=[Depends(require_trace_read_access)],
    )
    def model_report() -> dict[str, object]:
        """Yüklü modele bağlı değerlendirme raporunu döndür."""
        report = app.state.evaluation_report
        if report is None:
            raise HTTPException(
                status_code=404,
                detail="Değerlendirme raporu yapılandırılmadı.",
            )
        return report

    @app.get(
        "/registry",
        dependencies=[Depends(require_trace_read_access)],
    )
    def registry_view() -> dict[str, object]:
        """Kayıtlı modelleri ve aktif modeli salt okunur göster.

        Dosya her istekte yeniden okunur; yerel klasör yolları döndürülmez.
        """
        path = app.state.registry_path
        if path is None:
            raise HTTPException(
                status_code=404,
                detail="Model kayıt defteri yapılandırılmadı.",
            )
        try:
            registry = ModelRegistry(path)
            models = registry.models()
        except (RegistryError, OSError) as error:
            logger.warning(
                "handled_error",
                extra={
                    "request_id": current_request_id.get(),
                    "error_type": type(error).__name__,
                },
            )
            raise HTTPException(
                status_code=503,
                detail="Model kayıt defteri okunamıyor.",
            ) from error
        active = next(
            (sha for sha, info in models.items() if info["status"] == "active"),
            None,
        )
        return {
            "active_model_sha256": active,
            "serving_model_sha256": app.state.model_sha256,
            "models": [
                {
                    "model_sha256": sha,
                    "run_id": info["run_id"],
                    "status": info["status"],
                    # Yalnızca soy kaydı (lineage) olan modellerde.
                    **({"lineage": info["lineage"]} if "lineage" in info else {}),
                }
                for sha, info in models.items()
            ],
        }

    @app.get(
        "/monitoring/drift",
        dependencies=[Depends(require_trace_read_access)],
    )
    def drift_status(last: int = Query(500, ge=1, le=10000)) -> dict[str, object]:
        """Son tahminleri validation referansıyla karşılaştır (PSI).

        Yalnızca sunulan modele ve referansla aynı kalibrasyon durumuna ait
        kayıtlar kullanılır. Hiçbir kayıt yazılmaz.
        """
        reference = app.state.drift_reference
        store = app.state.trace_store
        if reference is None:
            raise HTTPException(
                status_code=404, detail="Drift referansı yapılandırılmadı."
            )
        if store is None:
            raise HTTPException(status_code=503, detail="Servis hazır değil.")
        by_hash = "calibration_sha256" in reference
        try:
            # New references carry the calibration bundle hash: traces are
            # separated by that hash. Older ones only by the calibrated flag.
            if by_hash:
                current = store.recent_values(
                    last,
                    app.state.model_sha256,
                    bool(reference["calibrated"]),
                    reference["calibration_sha256"],
                )
            else:
                current = store.recent_values(
                    last, app.state.model_sha256, bool(reference["calibrated"])
                )
        except SQLAlchemyError as error:
            logger.warning(
                "handled_error",
                extra={
                    "request_id": current_request_id.get(),
                    "error_type": type(error).__name__,
                },
            )
            raise HTTPException(
                status_code=503, detail="Tahmin kayıtları şu anda okunamıyor."
            ) from error

        probabilities = current["probabilities"]
        result: dict[str, object] = {
            "requests": current["requests"],
            "records": len(probabilities),
            "min_records": DRIFT_MIN_RECORDS,
            "reliable": len(probabilities) >= DRIFT_MIN_RECORDS,
            "calibrated": reference["calibrated"],
            "separated_by": "calibration_sha256" if by_hash else "calibrated_flag",
            "calibration_sha256": reference.get("calibration_sha256"),
            "reference_lineage": reference.get("lineage"),
            "probability_psi": None,
            "probability_level": None,
            "ood": None,
            "features": None,
        }
        if probabilities:
            prob_ref = reference["probability"]
            value = psi_from_bins(prob_ref["edges"], prob_ref["shares"], probabilities)
            result["probability_psi"] = value
            result["probability_level"] = psi_level(value)
        ood_ref = reference.get("ood")
        scores = current["ood_scores"]
        if ood_ref is not None and scores:
            value = psi_from_bins(ood_ref["edges"], ood_ref["shares"], scores)
            flags = current["ood_flags"]
            result["ood"] = {
                "records": len(scores),
                "score_psi": value,
                "score_level": psi_level(value),
                "reference_flag_rate": ood_ref["flag_rate"],
                "current_flag_rate": sum(flags) / len(flags),
            }
        feature_refs = reference.get("features")
        if isinstance(feature_refs, dict) and feature_refs and current["features"]:
            features: dict[str, object] = {}
            for name, feature_ref in feature_refs.items():
                values = current["features"].get(name)
                if not values:
                    continue
                value = psi_from_bins(
                    feature_ref["edges"], feature_ref["shares"], values
                )
                features[name] = {
                    "records": len(values),
                    "psi": value,
                    "level": psi_level(value),
                }
            result["features"] = features or None
        return result

    @app.post(
        "/feedback",
        status_code=201,
        response_model=FeedbackResponse,
        dependencies=[Depends(require_feedback_access)],
    )
    def add_feedback(payload: FeedbackRequest) -> FeedbackResponse:
        """Bir tahmin kaydına gerçek etiket ekle; ilk etiket değiştirilmez."""
        store = app.state.trace_store
        if store is None:
            raise HTTPException(status_code=503, detail="Servis hazır değil.")
        try:
            stored = store.add_feedback(
                str(payload.request_id),
                payload.record_index,
                payload.label,
                payload.source,
            )
        except FeedbackTargetNotFoundError as error:
            raise HTTPException(
                status_code=404, detail="Tahmin kaydı bulunamadı."
            ) from error
        except FeedbackConflictError as error:
            raise HTTPException(
                status_code=409, detail="Bu kayıt için etiket zaten var."
            ) from error
        except SQLAlchemyError as error:
            logger.warning(
                "handled_error",
                extra={
                    "request_id": current_request_id.get(),
                    "error_type": type(error).__name__,
                },
            )
            raise HTTPException(
                status_code=503, detail="Geri bildirim kaydedilemedi."
            ) from error
        return FeedbackResponse(**stored)

    @app.get(
        "/monitoring/performance",
        dependencies=[Depends(require_trace_read_access)],
    )
    def performance_status(
        last: int = Query(500, ge=1, le=10000),
    ) -> dict[str, object]:
        """Etiketli son kayıtlarla gerçek performans (yalnızca etiketliler).

        Yalnızca sunulan model ve aynı kalibrasyon paketine ait kayıtlar
        kullanılır. Etiketsiz kayıtlar ölçüme girmez. Hiçbir kayıt yazılmaz.
        """
        store = app.state.trace_store
        if store is None:
            raise HTTPException(status_code=503, detail="Servis hazır değil.")
        calibration = app.state.calibration
        calibration_sha256 = None if calibration is None else calibration.bundle_sha256
        try:
            current = store.labeled_values(
                last, app.state.model_sha256, calibration_sha256
            )
        except SQLAlchemyError as error:
            logger.warning(
                "handled_error",
                extra={
                    "request_id": current_request_id.get(),
                    "error_type": type(error).__name__,
                },
            )
            raise HTTPException(
                status_code=503, detail="Tahmin kayıtları şu anda okunamıyor."
            ) from error

        probabilities = np.asarray(current["probabilities"], dtype=np.float64)
        labels = np.asarray(current["labels"], dtype=np.float64)
        n_labeled = int(labels.size)
        total = int(current["records"])
        reliable = n_labeled >= PERFORMANCE_MIN_RECORDS
        result: dict[str, object] = {
            "model_sha256": app.state.model_sha256,
            "calibrated": calibration is not None,
            "calibration_sha256": calibration_sha256,
            "records": total,
            "n_labeled": n_labeled,
            "label_coverage": n_labeled / total if total else None,
            "min_records": PERFORMANCE_MIN_RECORDS,
            "reliable": reliable,
            "threshold": 0.5,
            "accuracy": None,
            "brier": None,
            "ece": None,
            "errors": None,
            "input_storage": {
                "enabled": app.state.store_inputs,
                "retention_days": app.state.input_retention_days,
            },
        }
        if reliable:
            predicted = (probabilities >= 0.5).astype(np.float64)
            errors = int(np.sum(predicted != labels))
            result["accuracy"] = 1.0 - errors / n_labeled
            result["errors"] = errors
            result["brier"] = brier_score(probabilities, labels)
            result["ece"] = expected_calibration_error(probabilities, labels)
        return result

    @app.get(
        "/predictions",
        dependencies=[Depends(require_trace_read_access)],
    )
    def list_predictions(
        limit: int = Query(20, ge=1, le=100),
        offset: int = Query(0, ge=0),
        decision: Literal[
            "reliable", "uncertain", "abstain", "human_review"
        ] | None = Query(None),
        model_sha256: str | None = Query(None, pattern=r"^[0-9a-f]{64}$"),
        artifact_id: str | None = Query(None, min_length=1, max_length=128),
        since: datetime | None = Query(None),
        until: datetime | None = Query(None),
    ) -> dict[str, object]:
        """Tahmin kayıtlarını yeniden eskiye sayfalı listele (özet).

        Filtreler isteğe bağlıdır; ``since``/``until`` saat dilimi içermelidir
        (ör. ``2026-01-01T00:00:00Z``). ``total`` filtreye uyan kayıt sayısıdır.
        """
        store = app.state.trace_store
        if store is None:
            raise HTTPException(status_code=503, detail="Servis hazır değil.")
        for name, moment in (("since", since), ("until", until)):
            if moment is not None and moment.tzinfo is None:
                raise HTTPException(
                    status_code=422,
                    detail=f"{name} must include a time zone (e.g. Z).",
                )
        try:
            total, items = store.list_recent(
                limit=limit,
                offset=offset,
                decision=decision,
                model_sha256=model_sha256,
                artifact_id=artifact_id,
                since=since,
                until=until,
            )
        except SQLAlchemyError as error:
            logger.warning(
                "handled_error",
                extra={
                    "request_id": current_request_id.get(),
                    "error_type": type(error).__name__,
                },
            )
            raise HTTPException(
                status_code=503,
                detail="Tahmin kayıtları şu anda okunamıyor.",
            ) from error
        return {"total": total, "limit": limit, "offset": offset, "items": items}

    @app.get(
        "/predictions/{request_id}",
        response_model=PredictionTraceResponse,
        dependencies=[Depends(require_trace_read_access)],
    )
    def get_prediction_trace(request_id: UUID) -> PredictionTraceResponse:
        """Yetkili istemciye saklanan tahmin kaydını döndür."""
        store = app.state.trace_store

        if store is None:
            raise HTTPException(
                status_code=503,
                detail="Servis hazır değil.",
            )

        try:
            trace = store.get(str(request_id), extended=True)
        except SQLAlchemyError as error:
            logger.warning(
                "handled_error",
                extra={
                    "request_id": current_request_id.get(),
                    "error_type": type(error).__name__,
                },
            )
            raise HTTPException(
                status_code=503,
                detail="Tahmin kaydı şu anda okunamıyor.",
            ) from error

        if trace is None:
            raise HTTPException(
                status_code=404,
                detail="Tahmin kaydı bulunamadı.",
            )

        return PredictionTraceResponse(**trace)

    register_read_views(app, logger)
    _document_raw_bodies(app)

    # CORS is off unless ML_CORS_ORIGINS lists exact origins. Added last so
    # it is the outermost layer (preflight answered before other checks).
    cors_origins = parse_cors_origins(os.environ.get("ML_CORS_ORIGINS"))
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cors_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=[
                "Content-Type",
                "X-Predict-Key",
                "X-Trace-Read-Key",
                "X-Feedback-Key",
                REQUEST_ID_HEADER,
            ],
            expose_headers=[REQUEST_ID_HEADER, "Retry-After"],
        )

    return app


# Endpoints whose body is read raw (validation depends on the loaded model):
# OpenAPI shows both accepted request shapes; runtime validation is unchanged.
_RAW_BODY_MODELS = {
    "/predict": (PredictionRequest, SchemaPredictionRequest),
    "/what-if": (WhatIfRequest, SchemaWhatIfRequest),
    "/explain": (ExplanationRequest, SchemaExplanationRequest),
}


def _document_raw_bodies(app: FastAPI) -> None:
    """Add pydantic request body schemas to OpenAPI for raw-body endpoints."""

    def openapi() -> dict:
        if app.openapi_schema:
            return app.openapi_schema
        schema = get_openapi(
            title=app.title, version=app.version, routes=app.routes
        )
        components = schema.setdefault("components", {}).setdefault("schemas", {})
        for path, models in _RAW_BODY_MODELS.items():
            operation = schema.get("paths", {}).get(path, {}).get("post")
            if operation is None:
                continue
            refs = []
            for model in models:
                body = model.model_json_schema(
                    ref_template="#/components/schemas/{model}"
                )
                for name, definition in body.pop("$defs", {}).items():
                    components.setdefault(name, definition)
                components.setdefault(model.__name__, body)
                refs.append({"$ref": f"#/components/schemas/{model.__name__}"})
            operation["requestBody"] = {
                "required": True,
                "content": {
                    "application/json": {
                        "schema": {
                            "anyOf": refs,
                            "description": (
                                "Legacy models accept the fixed record format; "
                                "schema-trained models accept records keyed by "
                                "the dataset schema (see GET /model/schema)."
                            ),
                        }
                    }
                },
            }
        app.openapi_schema = schema
        return schema

    app.openapi = openapi  # type: ignore[method-assign]