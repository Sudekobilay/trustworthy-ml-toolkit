import type { ModelSchema, SchemaField } from "../api/types";
import type { RawValues } from "./formModel";

export function FieldInput({
  field,
  value,
  onChange,
  error,
  idPrefix,
}: {
  field: SchemaField;
  value: string;
  onChange: (value: string) => void;
  error?: string;
  idPrefix: string;
}) {
  const id = `${idPrefix}-${field.name}`;
  const errorId = `${id}-error`;
  const range =
    typeof field.min === "number" || typeof field.max === "number"
      ? ` · ${field.min ?? "−∞"} to ${field.max ?? "∞"}`
      : "";
  const common = {
    id,
    "aria-invalid": error ? true : undefined,
    "aria-describedby": error ? errorId : undefined,
  } as const;
  let control;
  if (field.categories && field.categories.length > 0) {
    control = (
      <select {...common} value={value} onChange={(event) => onChange(event.target.value)}>
        {field.accepts_null && <option value="">(missing → imputed)</option>}
        {field.categories.map((category, index) => (
          <option key={String(category)} value={String(index)}>
            {String(category)}
          </option>
        ))}
      </select>
    );
  } else if (field.dtype === "bool") {
    control = (
      <select {...common} value={value} onChange={(event) => onChange(event.target.value)}>
        {field.accepts_null && <option value="">(missing → imputed)</option>}
        <option value="true">true</option>
        <option value="false">false</option>
      </select>
    );
  } else {
    control = (
      <input
        {...common}
        type={field.dtype === "string" ? "text" : "number"}
        step={field.dtype === "int" ? 1 : "any"}
        min={field.min ?? undefined}
        max={field.max ?? undefined}
        value={value}
        placeholder={field.accepts_null ? "empty = null (imputed)" : undefined}
        onChange={(event) => onChange(event.target.value)}
      />
    );
  }
  return (
    <div className="field">
      <label htmlFor={id}>
        {field.name}
        <small className="muted">
          {" "}
          {field.role} · {field.dtype}
          {range}
          {field.accepts_null ? " · nullable" : ""}
        </small>
      </label>
      {control}
      {error && (
        <small id={errorId} className="field-error">
          {error}
        </small>
      )}
    </div>
  );
}

export function FeatureForm({
  schema,
  values,
  onChange,
  errors,
  idPrefix = "f",
}: {
  schema: ModelSchema;
  values: RawValues;
  onChange: (values: RawValues) => void;
  errors: Record<string, string>;
  idPrefix?: string;
}) {
  return (
    <fieldset className="feature-grid">
      <legend className="sr-only">Input features</legend>
      {schema.fields.map((field) => (
        <FieldInput
          key={field.name}
          field={field}
          idPrefix={idPrefix}
          value={values[field.name] ?? ""}
          error={errors[field.name]}
          onChange={(value) => onChange({ ...values, [field.name]: value })}
        />
      ))}
    </fieldset>
  );
}
