import { describe, expect, it } from "vitest";
import { ApiError } from "../api/client";
import type { ModelSchema } from "../api/types";
import { decodeStoredInput } from "../components/storedInputs";
import { DEMO_RUN_ID, demoResponse } from "../demo/fixtures";
import { MODEL_SCHEMA } from "./utils";

describe("demo fixtures", () => {
  it("serve the measured Adult test metrics from docs/training-and-evaluation.md", () => {
    const report = demoResponse("/model/report") as { splits: Record<string, Record<string, unknown>> };
    expect(report.splits.test).toMatchObject({ count: 4905, roc_auc: 0.9, pr_auc: 0.753, brier: 0.107, ece: 0.018 });
    expect(report.splits.test.fairness).toMatchObject({ group: "sex", demographic_parity_gap: 0.179, equalized_odds_gap: 0.104 });
  });

  it("build the schema from examples/adult_schema.json without sensitive or target columns", () => {
    const schema = demoResponse("/model/schema") as ModelSchema;
    const names = schema.fields.map((f) => f.name);
    expect(names).toContain("age");
    expect(names).not.toContain("sex");
    expect(names).not.toContain("race");
    expect(names).not.toContain("income");
  });

  it("refuse writes and unknown endpoints with a demo error", () => {
    expect(() => demoResponse("/predict", { method: "POST" })).toThrow(ApiError);
    try {
      demoResponse("/monitoring/drift");
    } catch (error) {
      expect((error as ApiError).kind).toBe("demo");
    }
    expect(demoResponse(`/runs/${DEMO_RUN_ID}`)).toMatchObject({ run_id: DEMO_RUN_ID });
  });

  it("filter sample predictions by decision", () => {
    const page = demoResponse("/predictions", { query: { decision: "abstain", limit: 20 } }) as { total: number };
    expect(page.total).toBe(1);
  });
});

describe("decodeStoredInput", () => {
  it("maps stored category indexes back to schema values", () => {
    expect(decodeStoredInput(MODEL_SCHEMA as ModelSchema, { numerical: { age: 39.0 }, categorical: { color: 1 } })).toEqual({ age: 39, color: "green" });
  });
  it("returns null for rows that do not match the schema", () => {
    expect(decodeStoredInput(MODEL_SCHEMA as ModelSchema, { numerical: {}, categorical: { color: 9 } })).toBeNull();
  });
});
