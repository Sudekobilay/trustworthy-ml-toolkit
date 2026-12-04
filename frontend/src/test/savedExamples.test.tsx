import { beforeEach, describe, expect, it, vi } from "vitest";
import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { parseSavedExamples, type SavedExamples } from "../demo/savedExamples";
import { renderApp } from "./utils";

// The Predict page in the static demo build, with and without saved-examples.json.
const state = vi.hoisted(() => ({ doc: null as unknown }));
vi.mock("../config", () => ({ IS_DEMO: true }));
vi.mock("../demo/savedExamples", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../demo/savedExamples")>();
  return {
    ...actual,
    get SAVED_EXAMPLES() {
      return state.doc;
    },
  };
});

// Test-only document in the exporter's shape; not model output.
function example(id: string, title: string, probability: number) {
  return {
    id,
    title,
    record: { age: 39, workclass: "State-gov" },
    prediction: {
      request_id: `req-${id}`,
      artifact_id: "tabular_4dlyd8bm",
      probabilities: [probability],
      calibrated: true,
      trust: { policy: "probability_margin_v1", abstain_margin: 0.1, reliable_margin: 0.3, statuses: ["uncertain"] },
      ood: { threshold: 30, scores: [12.5], flagged: [false], method: "squared_mahalanobis", mode: "warn", bundle_sha256: null },
    },
    what_if: {
      artifact_id: "tabular_4dlyd8bm",
      feature: "hours_per_week",
      original_value: 40,
      original_probability: probability,
      calibrated: true,
      points: [{ value: 60, probability: 0.5, change: 0.5 - probability }],
    },
    explanation: {
      artifact_id: "tabular_4dlyd8bm",
      base_value: 0.24,
      background_sha256: "b".repeat(64),
      method: "permutation_shapley",
      permutations: 64,
      explanations: [{ prediction: probability, contributions: { age: 0.03, workclass: -0.01 } }],
    },
  };
}

const DOC = {
  format_version: 1,
  generated_at_utc: "2026-12-04T10:00:00+00:00",
  model: { artifact_id: "tabular_4dlyd8bm", capabilities: { ood: true } },
  examples: [example("a", "First example", 0.25), example("b", "Second example", 0.75)],
};
const LABEL = "Saved example — computed from model tabular_4dlyd8bm, not live";

describe("demo Predict page", () => {
  beforeEach(() => {
    state.doc = null;
  });

  it("stays unavailable without saved-examples.json", async () => {
    renderApp("/predict?tab=what-if");
    expect(await screen.findByText("What-if unavailable")).toBeInTheDocument();
    expect(screen.queryByText(LABEL)).not.toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Predict" })).toBeDisabled();
  });

  it("shows stored outputs for the chosen saved example and no free input", async () => {
    state.doc = parseSavedExamples(DOC);
    renderApp("/predict");
    expect((await screen.findAllByText(LABEL)).length).toBeGreaterThan(0);
    expect(screen.queryByRole("button", { name: "Predict" })).not.toBeInTheDocument();
    expect(screen.queryByRole("textbox")).not.toBeInTheDocument();
    expect(screen.getByText("25.0%")).toBeInTheDocument();
    expect(screen.getByText("Uncertain")).toBeInTheDocument();
    expect(screen.getByText(/Not flagged/)).toBeInTheDocument();

    await userEvent.click(screen.getByRole("radio", { name: "Second example" }));
    expect(screen.getByText("75.0%")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("tab", { name: "What-if" }));
    const table = screen.getByRole("table");
    expect(within(table).getByText("60")).toBeInTheDocument();
    expect(within(table).getByText("50.0%")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("tab", { name: "Explanation" }));
    expect(screen.queryByText(/unavailable/i)).not.toBeInTheDocument();
    expect(screen.getAllByText(LABEL).length).toBeGreaterThan(0);
  });

  it("demo banner keeps the API wording without saved examples", async () => {
    renderApp("/");
    expect(await screen.findByText(/Predict, explanations and monitoring need the API/)).toBeInTheDocument();
  });

  it("demo banner on the Overview says Predict shows saved examples", async () => {
    state.doc = parseSavedExamples(DOC);
    renderApp("/");
    expect(await screen.findByText(/Predict shows saved examples computed from the real model/)).toBeInTheDocument();
    expect(screen.queryByText(/Predict, explanations and monitoring need the API/)).not.toBeInTheDocument();
  });

  it("rejects documents without the exported shape", () => {
    expect(parseSavedExamples(undefined)).toBeNull();
    expect(parseSavedExamples({ ...DOC, examples: [] })).toBeNull();
    expect(parseSavedExamples(DOC) as SavedExamples).not.toBeNull();
  });
});
