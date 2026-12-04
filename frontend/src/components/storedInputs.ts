import type { InputRecord, ModelSchema } from "../api/types";

/** One stored trace input, as written by the backend (fastapi_boilerplate/app/input_contract.py). */
export type StoredInput = Record<string, Record<string, number>>;

/**
 * Turns a stored input back into a request record for /explain.
 * The backend stores numbers after imputation and categories as their index in
 * the schema's category list (legacy models store the raw category id). Returns
 * null when the stored row does not match the current schema.
 */
export function decodeStoredInput(schema: ModelSchema, stored: StoredInput): InputRecord | null {
  const record: InputRecord = {};
  const numerical = stored.numerical ?? {};
  const categorical = stored.categorical ?? {};
  for (const field of schema.fields) {
    if (field.name in numerical) {
      const value = numerical[field.name];
      record[field.name] = field.dtype === "int" ? Math.round(value) : value;
    } else if (field.name in categorical) {
      const code = categorical[field.name];
      if (field.categories && field.categories.length > 0) {
        if (!Number.isInteger(code) || code < 0 || code >= field.categories.length) return null;
        record[field.name] = field.categories[code];
      } else {
        record[field.name] = code;
      }
    } else {
      return null;
    }
  }
  return record;
}
