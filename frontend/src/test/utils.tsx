import { render } from "@testing-library/react";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { vi } from "vitest";
import { createQueryClient, Providers, routes } from "../App";
import type { Settings } from "../api/settings";

export const KEYS: Settings = { baseUrl: "/api", predictKey: "p-key", traceReadKey: "r-key", feedbackKey: "" };

type Handler = (url: URL, init: RequestInit) => { status?: number; body: unknown } | undefined;

/** Installs a fetch mock that answers by path; unknown paths return 404. */
export function mockFetch(handler: Handler) {
  const fn = vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = new URL(String(input), "http://localhost");
    const result = handler(url, init) ?? { status: 404, body: { detail: "not mocked" } };
    return new Response(JSON.stringify(result.body), {
      status: result.status ?? 200,
      headers: { "Content-Type": "application/json", "X-Request-ID": "req-test" },
    });
  });
  vi.stubGlobal("fetch", fn);
  return fn;
}

export function renderApp(path: string, settings: Settings = KEYS) {
  const router = createMemoryRouter(routes, { initialEntries: [path] });
  const client = createQueryClient();
  client.setDefaultOptions({ queries: { ...client.getDefaultOptions().queries, retry: false } });
  return render(
    <Providers client={client} settings={settings}>
      <RouterProvider router={router} />
    </Providers>,
  );
}

export const MODEL_INFO = {
  artifact_id: "run-1",
  model_type: "tabular_mlp",
  numerical_features: ["age"],
  categorical_cardinalities: [3],
  parameter_count: 1234,
  output: "probability",
  calibrated: false,
  categorical_features: ["color"],
  schema_name: "demo",
  schema_version: 1,
  schema_sha256: "a".repeat(64),
  lineage: null,
  capabilities: {
    explain_available: false,
    explain_method: null,
    what_if_available: true,
    calibration: false,
    ood: false,
    imputation: true,
    evaluation_report: false,
    drift_reference: false,
    registry: false,
  },
};

export const MODEL_SCHEMA = {
  source: "dataset_schema",
  schema_name: "demo",
  schema_version: 1,
  schema_sha256: "a".repeat(64),
  imputation: true,
  fields: [
    { name: "age", role: "numerical", dtype: "int", min: 0, max: 120, categories: null, accepts_null: true, imputation: 40 },
    { name: "color", role: "categorical", dtype: "string", min: null, max: null, categories: ["red", "green", "blue"], accepts_null: false, imputation: null },
  ],
};

export const REPORT = {
  schema_version: 1,
  model_sha256: "c".repeat(64),
  created_at_utc: "2026-12-03T10:00:00Z",
  splits: {
    test: {
      count: 4905,
      positive_rate: 0.24,
      roc_auc: 0.9,
      pr_auc: 0.753,
      brier: 0.107,
      ece: 0.018,
      fairness: {
        group: "sex",
        selection_rates: { Female: 0.08, Male: 0.26 },
        demographic_parity_gap: 0.179,
        false_positive_rate_gap: 0.05,
        false_negative_rate_gap: 0.1,
        equalized_odds_gap: 0.104,
        excluded_groups: [],
      },
      abstention: [{ abstain_margin: 0.1, coverage: 0.912, accuracy: 0.872 }],
    },
  },
};
