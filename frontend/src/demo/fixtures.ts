// Static data for the GitHub Pages demo build (VITE_DEMO=1).
//
// Measured values only: the Adult evaluation numbers are copied from
// docs/training-and-evaluation.md ("Adult results", run tabular_4dlyd8bm,
// measured 2026-12-03) and README.md. Values that were not published there
// (model SHA-256, per-group selection rates, FPR/FNR gaps, slices, training
// history) are left null rather than invented. The input schema comes from
// examples/adult_schema.json. Prediction records below are SAMPLE DATA for
// showing the screens; they were not produced by the model.
import adultContract from "../../../examples/adult_schema.json";
import { ApiError, type RequestOptions } from "../api/client";

export const DEMO_RUN_ID = "tabular_4dlyd8bm";
export const SAMPLE_NOTICE = "Sample data for the demo, not produced by the model.";

interface ContractColumn {
  name: string;
  role: string;
  dtype: string;
  nullable: boolean;
  min: number | null;
  max: number | null;
  categories: Array<string | number> | null;
}

const columns = (adultContract as { columns: ContractColumn[] }).columns;
// Sensitive and target columns are not model inputs.
const numerical = columns.filter((c) => c.role === "numerical");
const categorical = columns.filter((c) => c.role === "categorical");

export const DEMO_SCHEMA = {
  source: "dataset_schema",
  schema_name: "adult",
  schema_version: 1,
  schema_sha256: null,
  imputation: false,
  fields: [...numerical, ...categorical].map((c) => ({
    name: c.name,
    role: c.role,
    dtype: c.dtype,
    min: c.min,
    max: c.max,
    categories: c.categories,
    accepts_null: false,
    imputation: null,
  })),
};

const STATIC = "Not available in the static demo: there is no model server. Run the API locally to use it.";

export const DEMO_MODEL_INFO = {
  artifact_id: DEMO_RUN_ID,
  model_type: null,
  numerical_features: numerical.map((c) => c.name),
  categorical_features: categorical.map((c) => c.name),
  output: "probability",
  calibrated: false,
  schema_name: "adult",
  schema_version: 1,
  schema_sha256: null,
  lineage: null,
  capabilities: {
    explain_available: false,
    explain_method: null,
    what_if_available: false,
    calibration: false,
    ood: false,
    imputation: false,
    evaluation_report: true,
    drift_reference: false,
    registry: false,
  },
};

function fairness(dp: number, eo: number) {
  return {
    group: "sex",
    selection_rates: {},
    demographic_parity_gap: dp,
    false_positive_rate_gap: null,
    false_negative_rate_gap: null,
    equalized_odds_gap: eo,
    excluded_groups: null,
  };
}

// docs/training-and-evaluation.md, "Adult results".
export const DEMO_REPORT = {
  model_sha256: null,
  created_at_utc: null,
  splits: {
    validation: {
      count: 4737,
      positive_rate: null,
      roc_auc: 0.906,
      pr_auc: 0.769,
      brier: 0.1,
      ece: 0.007,
      fairness: fairness(0.188, 0.142),
      abstention: [
        { abstain_margin: 0.1, coverage: 0.909, accuracy: 0.887 },
        { abstain_margin: 0.3, coverage: 0.688, accuracy: 0.948 },
      ],
    },
    test: {
      count: 4905,
      positive_rate: null,
      roc_auc: 0.9,
      pr_auc: 0.753,
      brier: 0.107,
      ece: 0.018,
      fairness: fairness(0.179, 0.104),
      abstention: [
        { abstain_margin: 0.1, coverage: 0.912, accuracy: 0.872 },
        { abstain_margin: 0.3, coverage: 0.681, accuracy: 0.943 },
      ],
    },
  },
};

const RUN_SUMMARY = {
  run_id: DEMO_RUN_ID,
  model_sha256: null,
  model_type: null,
  task: null,
  status: null,
  schema_name: "adult",
  best_epoch: null,
  best_validation: null,
  test_evaluated: true,
  split_group_column: null,
  imputation: false,
  lineage: null,
  serving: true,
};

const RUN_DETAIL = {
  ...RUN_SUMMARY,
  integrity_verified: null,
  training_config: { epochs: 10, seed: 42 },
  history: null,
  evaluation_report: {
    model_sha256: null,
    created_at_utc: null,
    splits: Object.fromEntries(
      Object.entries(DEMO_REPORT.splits).map(([name, s]) => [
        name,
        { count: s.count, positive_rate: s.positive_rate, roc_auc: s.roc_auc, pr_auc: s.pr_auc, brier: s.brier, ece: s.ece },
      ]),
    ),
  },
  fairness: Object.fromEntries(Object.entries(DEMO_REPORT.splits).map(([name, s]) => [name, s.fairness])),
  calibration: null,
};

// --- Sample prediction traces (not model output) -------------------------
const TRUST = { policy: "probability_margin_v1", abstain_margin: 0.1, reliable_margin: 0.3 };

function sample(
  id: string,
  time: string,
  probabilities: number[],
  statuses: Array<"reliable" | "uncertain" | "abstain" | "human_review">,
) {
  return {
    request_id: id,
    artifact_id: DEMO_RUN_ID,
    created_at_utc: time,
    probabilities,
    calibrated: false,
    ood: null,
    model_sha256: null,
    trust: { ...TRUST, statuses },
    calibration_sha256: null,
    inputs: null,
  };
}

export const DEMO_TRACES = [
  sample("5d1c2a7e-0000-4000-8000-000000000001", "2026-12-03T14:05:00Z", [0.91], ["reliable"]),
  sample("5d1c2a7e-0000-4000-8000-000000000002", "2026-12-03T14:02:00Z", [0.68], ["uncertain"]),
  sample("5d1c2a7e-0000-4000-8000-000000000003", "2026-12-03T13:58:00Z", [0.54], ["abstain"]),
  sample("5d1c2a7e-0000-4000-8000-000000000004", "2026-12-03T13:51:00Z", [0.07, 0.33], ["reliable", "uncertain"]),
  sample("5d1c2a7e-0000-4000-8000-000000000005", "2026-12-03T13:40:00Z", [0.12], ["reliable"]),
];

function summary(t: (typeof DEMO_TRACES)[number]) {
  return {
    request_id: t.request_id,
    artifact_id: t.artifact_id,
    created_at_utc: t.created_at_utc,
    record_count: t.probabilities.length,
    calibrated: t.calibrated,
    model_sha256: t.model_sha256,
    statuses: t.trust.statuses,
  };
}

function notInDemo(): never {
  throw new ApiError(404, STATIC, null, null, "demo");
}

/** Answers a request from the fixtures; endpoints without fixtures fail with kind "demo". */
export function demoResponse(path: string, options: RequestOptions = {}): unknown {
  if ((options.method ?? "GET") !== "GET") {
    throw new ApiError(503, STATIC, null, null, "demo", options.auth ?? "none");
  }
  const query = options.query ?? {};
  switch (path) {
    case "/health/ready":
      return { status: "static demo" };
    case "/model/info":
      return DEMO_MODEL_INFO;
    case "/model/schema":
      return DEMO_SCHEMA;
    case "/model/report":
      return DEMO_REPORT;
    case "/runs":
      return { total: 1, limit: Number(query.limit ?? 20), offset: 0, items: [RUN_SUMMARY] };
    case "/predictions": {
      const decision = query.decision ? String(query.decision) : null;
      const items = DEMO_TRACES.filter((t) => !decision || (t.trust.statuses as string[]).includes(decision));
      const limit = Number(query.limit ?? 20);
      const offset = Number(query.offset ?? 0);
      return { total: items.length, limit, offset, items: items.slice(offset, offset + limit).map(summary) };
    }
  }
  if (path === `/runs/${DEMO_RUN_ID}`) return RUN_DETAIL;
  if (path.startsWith("/predictions/")) {
    const id = decodeURIComponent(path.slice("/predictions/".length));
    const trace = DEMO_TRACES.find((t) => t.request_id === id);
    if (trace) return trace;
  }
  return notInDemo();
}

export async function demoRequest<T>(path: string, options?: RequestOptions): Promise<T> {
  return demoResponse(path, options) as T;
}
