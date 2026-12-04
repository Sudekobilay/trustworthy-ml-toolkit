// Response types. Typed endpoints come from the generated OpenAPI file
// (src/api/schema.d.ts, `npm run openapi`). Endpoints that the backend
// declares as free-form objects are described by hand below, mirroring
// fastapi_boilerplate/app/views.py and main.py; every field is treated as
// optional data and rendered only when present.
import type { components } from "./schema";

type S = components["schemas"];

export type ModelInfo = S["ModelInfoResponse"];
export type Capabilities = S["ModelCapabilities"];
export type PredictionResponse = S["PredictionResponse"];
export type ExplanationResponse = S["ExplanationResponse"];
export type RecordExplanation = S["RecordExplanation"];
export type WhatIfResponse = S["WhatIfResponse"];
export type PredictionTrace = S["PredictionTraceResponse"];
export type TrustResponse = S["TrustResponse"];
export type OODResponse = S["OODResponse"];

export type TrustStatus = TrustResponse["statuses"][number];
export const TRUST_STATUSES: TrustStatus[] = ["reliable", "uncertain", "abstain", "human_review"];

export type FieldValue = number | string | boolean | null;
export type InputRecord = Record<string, FieldValue>;

export interface SchemaField {
  name: string;
  role: "numerical" | "categorical" | string;
  dtype: "float" | "int" | "string" | "bool" | string;
  min?: number | null;
  max?: number | null;
  categories?: (string | number | boolean)[] | null;
  accepts_null: boolean;
  imputation?: unknown;
}

export interface ModelSchema {
  source: "legacy_fixed" | "dataset_schema" | string;
  schema_name: string | null;
  schema_version: number | null;
  schema_sha256: string | null;
  imputation: boolean;
  fields: SchemaField[];
}

export interface Page<T> {
  total: number;
  limit: number;
  offset: number;
  items: T[];
}

export interface PredictionSummary {
  request_id: string;
  artifact_id: string;
  created_at_utc: string;
  record_count: number;
  calibrated: boolean;
  model_sha256: string | null;
  statuses: TrustStatus[] | null;
}

export interface Lineage {
  dataset_sha256?: string | null;
  schema_sha256?: string | null;
  split_sha256?: string | null;
  [key: string]: unknown;
}

export interface RunSummary {
  run_id: string;
  model_sha256: string | null;
  model_type: string | null;
  task: string | null;
  status: string | null;
  schema_name: string | null;
  best_epoch: number | null;
  best_validation: unknown;
  test_evaluated: boolean | null;
  split_group_column: string | null;
  imputation: boolean;
  lineage: Lineage | null;
  serving: boolean;
}

export interface SplitMetrics {
  count?: number | null;
  positive_rate?: number | null;
  roc_auc?: number | null;
  pr_auc?: number | null;
  brier?: number | null;
  ece?: number | null;
}

export interface FairnessSummary {
  group?: string;
  selection_rates?: Record<string, number>;
  demographic_parity_gap?: number | null;
  false_positive_rate_gap?: number | null;
  false_negative_rate_gap?: number | null;
  equalized_odds_gap?: number | null;
  excluded_groups?: string[];
}

export interface RunDetail extends RunSummary {
  // null only in the static demo, where the manifest is not checked.
  integrity_verified: boolean | null;
  feature_names?: string[] | null;
  categorical_feature_names?: string[] | null;
  model_config?: Record<string, unknown> | null;
  training_config?: Record<string, unknown> | null;
  split_config?: Record<string, unknown> | null;
  splits?: unknown;
  initial_validation?: unknown;
  history?: Array<Record<string, unknown>> | null;
  environment?: Record<string, unknown> | null;
  evaluation_report: {
    model_sha256?: string | null;
    created_at_utc?: string | null;
    splits: Record<string, SplitMetrics>;
  } | null;
  fairness: Record<string, FairnessSummary> | null;
  calibration: { method: string; temperature: number; bundle_sha256: string } | null;
}

export interface RegistryItem {
  model_sha256: string;
  run_id: string | null;
  status: string | null;
  serving: boolean;
  lineage?: Lineage;
}

export interface RegistryDetail extends RegistryItem {
  events: Array<Record<string, unknown>>;
}

export interface DriftStatus {
  requests: number;
  records: number;
  min_records: number;
  reliable: boolean;
  calibrated: boolean;
  separated_by: string;
  calibration_sha256: string | null;
  reference_lineage: Lineage | null;
  probability_psi: number | null;
  probability_level: string | null;
  ood: {
    records: number;
    score_psi: number;
    score_level: string;
    reference_flag_rate: number;
    current_flag_rate: number;
  } | null;
  features: Record<string, { records: number; psi: number; level: string }> | null;
}

export interface PerformanceStatus {
  model_sha256: string | null;
  calibrated: boolean;
  calibration_sha256: string | null;
  records: number;
  n_labeled: number;
  label_coverage: number | null;
  min_records: number;
  reliable: boolean;
  threshold: number;
  accuracy: number | null;
  brier: number | null;
  ece: number | null;
  errors: number | null;
  input_storage: { enabled: boolean; retention_days: number | null };
}

export interface AbstentionPoint {
  abstain_margin: number;
  coverage: number;
  accuracy: number | null;
}

/** One split of the evaluation report served at /model/report (see core_engine/ml_engine/evaluation_report.py). */
export interface ReportSplit extends SplitMetrics {
  fairness?: FairnessSummary | null;
  abstention?: AbstentionPoint[] | null;
  slices?: {
    min_samples?: number;
    columns?: Record<string, Record<string, Record<string, unknown>>>;
  } | null;
}

export interface ModelReport {
  schema_version?: number;
  model_sha256: string | null;
  created_at_utc: string | null;
  splits: Record<string, ReportSplit>;
  environment?: Record<string, unknown> | null;
}

export interface FeedbackResponse {
  id: number;
  request_id: string;
  record_index: number;
  label: number;
  source: string | null;
  model_sha256: string | null;
  created_at_utc: string;
}
