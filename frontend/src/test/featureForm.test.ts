import { describe, expect, it } from "vitest";
import { buildRecord } from "../components/formModel";
import type { ModelSchema } from "../api/types";
import { MODEL_SCHEMA } from "./utils";

const schema = MODEL_SCHEMA as ModelSchema;

describe("buildRecord", () => {
  it("converts typed values and categories", () => {
    expect(buildRecord(schema, { age: "39", color: "2" })).toEqual({ record: { age: 39, color: "blue" }, errors: {} });
  });
  it("sends null for an empty nullable field", () => {
    expect(buildRecord(schema, { age: "", color: "0" }).record).toEqual({ age: null, color: "red" });
  });
  it("rejects out-of-range, non-integer and missing non-nullable values", () => {
    expect(buildRecord(schema, { age: "200", color: "" }).errors).toEqual({
      age: "Must be ≤ 120.",
      color: "Required (this model does not impute missing values).",
    });
    expect(buildRecord(schema, { age: "1.5", color: "0" }).errors.age).toMatch(/whole/);
  });
});
