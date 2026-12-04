import { describe, expect, it } from "vitest";
import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { KEYS, MODEL_INFO, MODEL_SCHEMA, REPORT, mockFetch, renderApp } from "./utils";

describe("app shell and overview", () => {
  it("renders navigation groups and honest capabilities", async () => {
    mockFetch((url) => {
      if (url.pathname === "/api/health/ready") return { body: { status: "ready" } };
      if (url.pathname === "/api/model/info") return { body: MODEL_INFO };
      if (url.pathname === "/api/model/report") return { status: 404, body: { detail: "Değerlendirme raporu yapılandırılmadı." } };
      if (url.pathname === "/api/predictions") return { body: { total: 0, limit: 10, offset: 0, items: [] } };
      return undefined;
    });
    renderApp("/");
    const nav = screen.getByRole("navigation", { name: "Main" });
    for (const group of ["Overview", "Predictions", "Models", "Operations", "System"]) {
      expect(within(nav).getByRole("heading", { name: group })).toBeInTheDocument();
    }
    expect(await screen.findByText("API ready")).toBeInTheDocument();
    const explainRow = (await screen.findByText("Explanations (/explain)")).closest("li")!;
    expect(within(explainRow).getByText("Unavailable")).toBeInTheDocument();
    expect(within(explainRow).getByText(/ML_EXPLAIN_DIR/)).toBeInTheDocument();
    const imputationRow = screen.getByText("Missing-value imputation").closest("li")!;
    expect(within(imputationRow).getByText("Available")).toBeInTheDocument();
    expect(await screen.findByText(/Evaluation metrics unavailable/)).toBeInTheDocument();
    expect((await screen.findAllByText("No predictions recorded yet.")).length).toBeGreaterThan(0);
    expect(screen.queryByText(/live/i)).not.toBeInTheDocument();
  });

  it("shows test metrics from the evaluation report", async () => {
    mockFetch((url) => {
      if (url.pathname === "/api/model/report") return { body: REPORT };
      if (url.pathname === "/api/model/info") return { body: MODEL_INFO };
      if (url.pathname === "/api/health/ready") return { body: { status: "ready" } };
      return undefined;
    });
    renderApp("/");
    expect(await screen.findByText("0.900")).toBeInTheDocument();
    expect(screen.getByText("0.753")).toBeInTheDocument();
    expect(screen.getByText("0.018")).toBeInTheDocument();
  });

  it("shows a clean connect state, not an error, when the read key is missing", async () => {
    mockFetch((url) => {
      if (url.pathname === "/api/health/ready") return { body: { status: "ready" } };
      if (url.pathname === "/api/model/info") return { body: MODEL_INFO };
      return undefined;
    });
    renderApp("/", { ...KEYS, traceReadKey: "" });
    expect((await screen.findAllByText("Connect to see this")).length).toBeGreaterThan(0);
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    expect(screen.getAllByRole("link", { name: "Settings" }).length).toBeGreaterThan(0);
  });

  it("shows a readable error when the backend is down", async () => {
    mockFetch(() => ({ status: 503, body: { detail: "Model hazır değil." } }));
    renderApp("/");
    const alerts = await screen.findAllByRole("alert");
    expect(alerts[0]).toHaveTextContent(/HTTP 503/);
    expect(alerts[0]).toHaveTextContent(/Model hazır değil/);
  });

  it("saves keys on the settings page with the local-use notice", async () => {
    mockFetch(() => ({ status: 503, body: { detail: "down" } }));
    renderApp("/");
    await userEvent.click(screen.getByRole("link", { name: "Settings" }));
    const form = await screen.findByRole("form", { name: "Connection settings" });
    expect(screen.getByText(/local and demo use/i)).toBeInTheDocument();
    await userEvent.clear(within(form).getByLabelText(/Predict key/));
    await userEvent.type(within(form).getByLabelText(/Predict key/), "new");
    await userEvent.click(within(form).getByRole("button", { name: "Save" }));
    expect(JSON.parse(window.sessionStorage.getItem("tmlt.console.settings")!).predictKey).toBe("new");
  });
});

describe("predict", () => {
  it("builds the form from the schema and shows the trust decision", async () => {
    const fetch = mockFetch((url, init) => {
      if (url.pathname === "/api/model/schema") return { body: MODEL_SCHEMA };
      if (url.pathname === "/api/model/info") return { body: MODEL_INFO };
      if (url.pathname === "/api/predict" && init.method === "POST") {
        return {
          body: {
            request_id: "11111111-1111-1111-1111-111111111111",
            artifact_id: "run-1",
            probabilities: [0.62],
            calibrated: false,
            ood: null,
            trust: { policy: "probability_margin_v1", abstain_margin: 0.1, reliable_margin: 0.3, statuses: ["uncertain"] },
            imputed_features: [["age"]],
          },
        };
      }
      return undefined;
    });
    renderApp("/predict");
    const age = await screen.findByLabelText(/^age/);
    await userEvent.clear(age);
    await userEvent.selectOptions(screen.getByLabelText(/^color/), "green");
    await userEvent.click(screen.getByRole("button", { name: "Predict" }));
    expect(await screen.findByText("62.0%")).toBeInTheDocument();
    expect(screen.getByText("Uncertain")).toBeInTheDocument();
    expect(screen.getByText("age", { selector: "dd" })).toBeInTheDocument();
    const call = fetch.mock.calls.find(([u]) => String(u).endsWith("/predict"))!;
    expect(JSON.parse(String(call[1]?.body))).toEqual({ records: [{ age: null, color: "green" }] });
  });
});

describe("prediction logs", () => {
  it("lists traces and opens the evidence chain", async () => {
    const sha = "b".repeat(64);
    mockFetch((url) => {
      if (url.pathname === "/api/predictions") {
        expect(url.searchParams.get("limit")).toBe("20");
        return {
          body: {
            total: 1,
            limit: 20,
            offset: 0,
            items: [
              { request_id: "22222222-2222-2222-2222-222222222222", artifact_id: "run-1", created_at_utc: "2026-01-01T00:00:00Z", record_count: 1, calibrated: false, model_sha256: sha, statuses: ["reliable"] },
            ],
          },
        };
      }
      if (url.pathname.startsWith("/api/predictions/")) {
        return {
          body: {
            request_id: "22222222-2222-2222-2222-222222222222",
            artifact_id: "run-1",
            created_at_utc: "2026-01-01T00:00:00Z",
            probabilities: [0.9],
            calibrated: false,
            ood: null,
            model_sha256: sha,
            trust: { policy: "probability_margin_v1", abstain_margin: 0.1, reliable_margin: 0.3, statuses: ["reliable"] },
            calibration_sha256: null,
            inputs: null,
          },
        };
      }
      if (url.pathname.startsWith("/api/registry/models/")) return { status: 404, body: { detail: "Model kayıt defteri yapılandırılmadı." } };
      if (url.pathname === "/api/runs/run-1") {
        return { body: { run_id: "run-1", model_sha256: sha, integrity_verified: true, lineage: null, serving: true, evaluation_report: null, fairness: null, calibration: null } };
      }
      return undefined;
    });
    renderApp("/predictions");
    const cell = await screen.findByText("run-1");
    await userEvent.click(cell);
    const panel = await screen.findByRole("complementary", { name: "Evidence chain" });
    expect(await within(panel).findByText("90.0%")).toBeInTheDocument();
    expect(await within(panel).findByText(/Registry entry unavailable/)).toBeInTheDocument();
    expect(await within(panel).findByText("verified")).toBeInTheDocument();
    expect(within(panel).getByText("yes")).toBeInTheDocument();
  });
});
