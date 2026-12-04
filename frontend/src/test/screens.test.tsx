import { describe, expect, it } from "vitest";
import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MODEL_INFO, MODEL_SCHEMA, REPORT, mockFetch, renderApp } from "./utils";

const RID = "33333333-3333-3333-3333-333333333333";

function trace(inputs: unknown) {
  return {
    request_id: RID,
    artifact_id: "run-1",
    created_at_utc: "2026-01-01T00:00:00Z",
    probabilities: [0.2],
    calibrated: false,
    ood: { method: "squared_mahalanobis", threshold: 9, scores: [12.5], flagged: [true], mode: "warn" },
    model_sha256: null,
    trust: { policy: "probability_margin_v1", abstain_margin: 0.1, reliable_margin: 0.3, statuses: ["human_review"] },
    calibration_sha256: null,
    inputs,
  };
}

describe("predict tabs", () => {
  it("shows unavailable explanations with the reason and runs what-if", async () => {
    const fetch = mockFetch((url, init) => {
      if (url.pathname === "/api/model/schema") return { body: MODEL_SCHEMA };
      if (url.pathname === "/api/model/info") return { body: MODEL_INFO };
      if (url.pathname === "/api/what-if" && init.method === "POST") {
        return { body: { feature: "age", original_value: 0, original_probability: 0.4, points: [{ value: 50, probability: 0.55, change: 0.15 }], imputed_features: [] } };
      }
      return undefined;
    });
    renderApp("/predict?tab=explanation");
    expect(await screen.findByText(/Explanations unavailable/)).toBeInTheDocument();
    expect(screen.getByText(/ML_EXPLAIN_DIR/)).toBeInTheDocument();

    await userEvent.click(screen.getByRole("tab", { name: "What-if" }));
    const value = screen.getByLabelText(/^age/, { selector: "#whatif-value-age" });
    await userEvent.clear(value);
    await userEvent.type(value, "50");
    await userEvent.click(screen.getByRole("button", { name: "Compare" }));
    expect(await screen.findByText("55.0%")).toBeInTheDocument();
    expect(screen.getByText("+15.00%")).toBeInTheDocument();
    const call = fetch.mock.calls.find(([u]) => String(u).endsWith("/what-if"))!;
    expect(JSON.parse(String(call[1]?.body))).toMatchObject({ feature: "age", values: [50] });
  });
});

describe("evidence chain", () => {
  it("keeps filters in the URL and explains why an explanation cannot be recomputed", async () => {
    const fetch = mockFetch((url) => {
      if (url.pathname === "/api/predictions") {
        return { body: { total: 1, limit: 20, offset: 0, items: [{ request_id: RID, artifact_id: "run-1", created_at_utc: "2026-01-01T00:00:00Z", record_count: 1, calibrated: false, model_sha256: null, statuses: ["human_review"] }] } };
      }
      if (url.pathname === `/api/predictions/${RID}`) return { body: trace(null) };
      if (url.pathname === "/api/model/schema") return { body: MODEL_SCHEMA };
      if (url.pathname === "/api/model/info") return { body: { ...MODEL_INFO, capabilities: { ...MODEL_INFO.capabilities, explain_available: true } } };
      return undefined;
    });
    renderApp(`/predictions?decision=human_review&id=${RID}`);
    const panel = await screen.findByRole("complementary", { name: "Evidence chain" });
    expect(await within(panel).findByText(/Inputs were not stored, so the explanation cannot be recomputed/)).toBeInTheDocument();
    expect(within(panel).getByText("Flagged")).toBeInTheDocument();
    expect(within(panel).getAllByText("Human review").length).toBeGreaterThan(0);
    const listCall = fetch.mock.calls.find(([u]) => String(u).includes("/predictions?"))!;
    expect(String(listCall[0])).toContain("decision=human_review");
  });

  it("recomputes the explanation from stored inputs and labels it as recomputed", async () => {
    const fetch = mockFetch((url, init) => {
      if (url.pathname === "/api/predictions") return { body: { total: 0, limit: 20, offset: 0, items: [] } };
      if (url.pathname === `/api/predictions/${RID}`) return { body: trace([{ numerical: { age: 39 }, categorical: { color: 2 } }]) };
      if (url.pathname === "/api/model/schema") return { body: MODEL_SCHEMA };
      if (url.pathname === "/api/model/info") return { body: { ...MODEL_INFO, capabilities: { ...MODEL_INFO.capabilities, explain_available: true } } };
      if (url.pathname === "/api/explain" && init.method === "POST") {
        return { body: { method: "exact", permutations: null, base_value: 0.3, explanations: [{ prediction: 0.2, contributions: { age: -0.05, color: -0.05 }, ood_flagged: true, imputed_features: null }], warning: null } };
      }
      return undefined;
    });
    renderApp(`/predictions?id=${RID}`);
    const panel = await screen.findByRole("complementary", { name: "Evidence chain" });
    await userEvent.click(await within(panel).findByRole("button", { name: "Recompute explanation" }));
    expect(await within(panel).findByText(/Recomputed now · not the value at prediction time/)).toBeInTheDocument();
    const call = fetch.mock.calls.find(([u]) => String(u).endsWith("/explain"))!;
    expect(JSON.parse(String(call[1]?.body))).toEqual({ records: [{ age: 39, color: "blue" }] });
  });
});

describe("models and monitoring", () => {
  it("shows evaluation metrics and the fairness note", async () => {
    mockFetch((url) => {
      if (url.pathname === "/api/model/report") return { body: REPORT };
      return undefined;
    });
    renderApp("/models");
    expect(await screen.findByText("4905")).toBeInTheDocument();
    expect(screen.getByText("0.912")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("tab", { name: "Fairness" }));
    expect(await screen.findByText("0.179")).toBeInTheDocument();
    expect(screen.getByText(/No fairness mitigation is applied/)).toBeInTheDocument();
  });

  it("reports missing drift reference as unavailable and sends feedback", async () => {
    const fetch = mockFetch((url, init) => {
      if (url.pathname === "/api/monitoring/drift") return { status: 404, body: { detail: "Drift referansı yapılandırılmadı." } };
      if (url.pathname === "/api/monitoring/performance") {
        return { body: { model_sha256: null, calibrated: false, calibration_sha256: null, records: 10, n_labeled: 2, label_coverage: 0.2, min_records: 50, reliable: false, threshold: 0.5, accuracy: null, brier: null, ece: null, errors: null, input_storage: { enabled: false, retention_days: null } } };
      }
      if (url.pathname === "/api/feedback" && init.method === "POST") {
        return { body: { id: 7, request_id: RID, record_index: 0, label: 0, source: null, model_sha256: null, created_at_utc: "2026-01-01T00:00:00Z" } };
      }
      return undefined;
    });
    renderApp("/monitoring", { baseUrl: "/api", predictKey: "", traceReadKey: "r", feedbackKey: "f" });
    expect(await screen.findByText(/Drift monitoring unavailable/)).toBeInTheDocument();
    expect(await screen.findByText(/Not enough data yet: 2 of at least 50/)).toBeInTheDocument();
    await userEvent.type(screen.getByLabelText("Request ID"), RID);
    await userEvent.selectOptions(screen.getByLabelText("True label"), "0");
    await userEvent.click(screen.getByRole("button", { name: "Send label" }));
    expect(await screen.findByText("Stored as feedback #7")).toBeInTheDocument();
    const call = fetch.mock.calls.find(([u]) => String(u).endsWith("/feedback"))!;
    expect((call[1]?.headers as Record<string, string>)["X-Feedback-Key"]).toBe("f");
    expect(JSON.parse(String(call[1]?.body))).toEqual({ request_id: RID, record_index: 0, label: 0 });
  });
});
