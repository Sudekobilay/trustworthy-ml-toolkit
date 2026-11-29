"""Sentetik model API'sinin istek ve yanıt sözleşmeleri."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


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


class PredictionResponse(BaseModel):
    """Tahmin olasılıkları ve isteğe bağlı OOD uyarıları."""

    # Yanlış alan adlarının sessizce yok sayılmasını önler.
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    request_id: str
    artifact_id: str
    probabilities: list[Annotated[float, Field(ge=0, le=1)]]
    calibrated: bool = False
    ood: OODResponse | None = None


class ModelInfoResponse(BaseModel):
    """Servisin kullandığı modelin temel bilgileri."""

    artifact_id: str
    model_type: str
    numerical_features: list[str]
    categorical_cardinalities: list[int]
    parameter_count: int
    output: str
    calibrated: bool


class PredictionTraceResponse(BaseModel):
    """Yetkili istemciye döndürülen saklanmış tahmin kaydı."""

    request_id: str
    artifact_id: str
    created_at_utc: str
    probabilities: list[Annotated[float, Field(ge=0, le=1)]]
    calibrated: bool
    # OOD verisi olmayan eski kayıtlarda ve OOD kapalıyken None döner.
    ood: OODResponse | None = None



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


class ExplanationResponse(BaseModel):
    """Shapley açıklamaları; katkılar toplamı = tahmin - base_value."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    artifact_id: str
    method: str = "exact_shapley_interventional"
    base_value: Annotated[float, Field(ge=0, le=1)]
    background_sha256: str
    explanations: list[RecordExplanation]
    warning: str | None = None
