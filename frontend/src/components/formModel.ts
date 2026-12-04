import type { FieldValue, InputRecord, ModelSchema, SchemaField } from "../api/types";

/** Raw form state: text for inputs, or the index of a category ("" = empty). */
export type RawValues = Record<string, string>;

export function initialValues(schema: ModelSchema): RawValues {
  const values: RawValues = {};
  for (const field of schema.fields) {
    if (field.categories && field.categories.length > 0) values[field.name] = "0";
    else if (typeof field.min === "number") values[field.name] = String(field.min);
    else values[field.name] = field.dtype === "string" ? "" : "0";
  }
  return values;
}

/** Converts one raw value; returns an error message instead when invalid. */
export function convertValue(field: SchemaField, raw: string): { value: FieldValue } | { error: string } {
  const categories = field.categories ?? null;
  if (raw.trim() === "") {
    return field.accepts_null ? { value: null } : { error: "Required (this model does not impute missing values)." };
  }
  if (categories && categories.length > 0) {
    const index = Number(raw);
    if (!Number.isInteger(index) || index < 0 || index >= categories.length) return { error: "Choose a category." };
    return { value: categories[index] };
  }
  if (field.dtype === "string") return { value: raw };
  if (field.dtype === "bool") {
    if (raw === "true") return { value: true };
    if (raw === "false") return { value: false };
    return { error: "Choose true or false." };
  }
  const number = Number(raw);
  if (!Number.isFinite(number)) return { error: "Enter a number." };
  if (field.dtype === "int" && !Number.isInteger(number)) return { error: "Enter a whole number." };
  if (typeof field.min === "number" && number < field.min) return { error: `Must be ≥ ${field.min}.` };
  if (typeof field.max === "number" && number > field.max) return { error: `Must be ≤ ${field.max}.` };
  return { value: number };
}

export function buildRecord(
  schema: ModelSchema,
  raw: RawValues,
): { record: InputRecord; errors: Record<string, string> } {
  const record: InputRecord = {};
  const errors: Record<string, string> = {};
  for (const field of schema.fields) {
    const result = convertValue(field, raw[field.name] ?? "");
    if ("error" in result) errors[field.name] = result.error;
    else record[field.name] = result.value;
  }
  return { record, errors };
}
