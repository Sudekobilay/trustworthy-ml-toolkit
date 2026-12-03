"""Sentetik model API'sinin istek ve yanıt sözleşmeleri."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
)


class PredictionRecord(BaseModel):
    """Tek kayıt için ham model girdileri."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )

    feature_1: float
    feature_2: float
    category_id: Annotated[int, Field(ge=0, le=3)]


class PredictionRequest(BaseModel):
    """Bir istekte 1–128 kayıt kabul et."""

    model_config = ConfigDict(extra="forbid", strict=True)

    records: Annotated[
        list[PredictionRecord],
        Field(min_length=1, max_length=128),
    ]


# Şemayla eğitilmiş modellerde kayıt alanları modelin veri şemasından gelir;
# alan adı, tür, aralık ve kategori kontrolü input_contract modülündedir.
SchemaValue = StrictBool | StrictInt | StrictFloat | StrictStr
# null is accepted here and decided by the contract: imputed when the run has
# a training-time imputation record, otherwise rejected with 422.
SchemaRecord = dict[str, SchemaValue | None]


class SchemaPredictionRequest(BaseModel):
    """Şemalı model için 1–128 kayıt."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    records: Annotated[list[SchemaRecord], Field(min_length=1, max_length=128)]


class SchemaExplanationRequest(BaseModel):
    """Şemalı model için 1–8 kayıt."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    records: Annotated[list[SchemaRecord], Field(min_length=1, max_length=8)]


class SchemaWhatIfRequest(BaseModel):
    """Şemalı model için what-if: özellik adı şemadan doğrulanır."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    record: SchemaRecord
    feature: Annotated[str, Field(min_length=1, max_length=256)]
    values: Annotated[
        list[StrictInt | StrictFloat | StrictStr], Field(min_length=1, max_length=32)
    ]


class OODResponse(BaseModel):
    """Girdi sırasıyla sayısal dağılım uzaklığı sonuçları."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    method: str = "squared_mahalanobis"
    threshold: Annotated[float, Field(ge=0)]
    scores: list[Annotated[float, Field(ge=0)]]
    flagged: list[bool]
    mode: str = "warn"
    # Kullanılan OOD paketinin değişmez kimliği (manifest SHA-256).
    # Bu alan eklenmeden önce kaydedilen OOD sonuçlarında None olur.
    bundle_sha256: str | None = None


class TrustResponse(BaseModel):
    """Kayıt başına güven durumu: reliable, uncertain, abstain, human_review.

    Pay = |olasılık - 0.5|. OOD işaretli kayıt her zaman human_review olur.
    Yanıtta döner ve eşiklerle birlikte veritabanına kaydedilir.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    policy: str = "probability_margin_v1"
    abstain_margin: Annotated[float, Field(ge=0, le=0.5)]
    reliable_margin: Annotated[float, Field(ge=0, le=0.5)]
    statuses: list[Literal["reliable", "uncertain", "abstain", "human_review"]]


class PredictionResponse(BaseModel):
    """Tahmin olasılıkları ve isteğe bağlı OOD uyarıları."""

    # Yanlış alan adlarının sessizce yok sayılmasını önler.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    request_id: str
    artifact_id: str
    probabilities: list[Annotated[float, Field(ge=0, le=1)]]
    calibrated: bool = False
    ood: OODResponse | None = None
    trust: TrustResponse | None = None
    # Only for runs with a training-time imputation record: per record, the
    # features whose null value was replaced by the fitted value.
    imputed_features: list[list[str]] | None = None


class LineageSummary(BaseModel):
    """Modelin eğitildiği veri sürümünün özetleri."""

    dataset_sha256: str | None = None
    schema_sha256: str | None = None
    split_sha256: str | None = None


class ModelCapabilities(BaseModel):
    """Feature flags of the running service."""

    explain_available: bool
    # exact_shapley_interventional | permutation_shapley_interventional | None
    explain_method: str | None = None
    what_if_available: bool = True
    calibration: bool
    ood: bool
    imputation: bool
    evaluation_report: bool
    drift_reference: bool
    registry: bool


class ModelInfoResponse(BaseModel):
    """Servisin kullandığı modelin temel bilgileri."""

    artifact_id: str
    model_type: str
    numerical_features: list[str]
    categorical_cardinalities: list[int]
    parameter_count: int
    output: str
    calibrated: bool
    # Yalnızca şemayla eğitilmiş modellerde dolu.
    categorical_features: list[str] | None = None
    schema_name: str | None = None
    schema_version: int | None = None
    schema_sha256: str | None = None
    # Yalnızca veri soy kaydı (lineage) olan modellerde dolu.
    lineage: LineageSummary | None = None
    # What this deployment can do (UI can hide unavailable actions).
    capabilities: ModelCapabilities | None = None


class PredictionTraceResponse(BaseModel):
    """Yetkili istemciye döndürülen saklanmış tahmin kaydı."""

    request_id: str
    artifact_id: str
    created_at_utc: str
    probabilities: list[Annotated[float, Field(ge=0, le=1)]]
    calibrated: bool
    # OOD verisi olmayan eski kayıtlarda ve OOD kapalıyken None döner.
    ood: OODResponse | None = None
    # Eski kayitlarda None doner.
    model_sha256: str | None = None
    trust: TrustResponse | None = None
    # Kalibrasyon paketi kimliği; kalibrasyonsuz ve eski kayıtlarda None.
    calibration_sha256: str | None = None
    # ML_STORE_INPUTS açıkken saklanan model girdileri; yoksa None.
    inputs: list[dict[str, dict[str, float | int]]] | None = None


class FeedbackRequest(BaseModel):
    """Bir tahmin kaydı için gerçek etiket."""

    model_config = ConfigDict(extra="forbid", strict=True)

    request_id: Annotated[UUID, Field(strict=False)]
    record_index: Annotated[int, Field(ge=0)]
    label: Annotated[int, Field(ge=0, le=1)]
    source: Annotated[str, Field(min_length=1, max_length=64)] | None = None


class FeedbackResponse(BaseModel):
    """Saklanan geri bildirim kaydı."""

    id: int
    request_id: str
    record_index: int
    label: int
    source: str | None = None
    model_sha256: str | None = None
    created_at_utc: str


class ExplanationRequest(BaseModel):
    """Açıklama hesaplaması pahalıdır; istek başına 1–8 kayıt."""

    model_config = ConfigDict(extra="forbid", strict=True)

    records: Annotated[
        list[PredictionRecord],
        Field(min_length=1, max_length=8),
    ]


class RecordExplanation(BaseModel):
    """Tek kaydın tahmini ve özellik katkıları (olasılık puanı olarak)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    prediction: Annotated[float, Field(ge=0, le=1)]
    contributions: dict[str, float]
    # OOD yapılandırılmışsa: bu kayıt eğitim dağılımının dışında mı?
    ood_flagged: bool | None = None
    # Only for runs with imputation: features filled by imputation.
    imputed_features: list[str] | None = None


class ExplanationResponse(BaseModel):
    """Shapley açıklamaları; katkılar toplamı = tahmin - base_value."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    artifact_id: str
    # exact_shapley_interventional or permutation_shapley_interventional
    method: str = "exact_shapley_interventional"
    # Sampled method only: number of feature orders (seeded, deterministic).
    permutations: int | None = None
    base_value: Annotated[float, Field(ge=0, le=1)]
    background_sha256: str
    explanations: list[RecordExplanation]
    warning: str | None = None


class WhatIfRequest(BaseModel):
    """Tek kayıtta bir özelliği 1–32 değere ayarlayıp tahmini yeniden al."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    record: PredictionRecord
    feature: Literal["feature_1", "feature_2", "category_id"]
    values: Annotated[list[float], Field(min_length=1, max_length=32)]


class WhatIfPointResponse(BaseModel):
    # Şemalı modelde kategorik değerler kaynak verideki gibi (ör. metin) döner.
    value: float | str
    probability: Annotated[float, Field(ge=0, le=1)]
    change: float


class WhatIfResponse(BaseModel):
    """Karşı-olgusal model sorgusu: modelin davranışını gösterir, nedensellik değil."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    artifact_id: str
    feature: str
    original_value: float | str
    original_probability: Annotated[float, Field(ge=0, le=1)]
    calibrated: bool
    points: list[WhatIfPointResponse]
    # Only for runs with imputation: features of the record that were imputed.
    imputed_features: list[str] | None = None
