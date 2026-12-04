// Saved Predict-page examples for the static demo.
//
// saved-examples.json is written by examples/export_demo_examples.py from the
// responses of a running API that serves the real model. The repository does
// not ship the file; without it the demo keeps showing Predict as unavailable.
import type { ExplanationResponse, InputRecord, ModelInfo, PredictionResponse, WhatIfResponse } from "../api/types";

export interface SavedExample {
  id: string;
  title: string;
  record: InputRecord;
  prediction: PredictionResponse;
  what_if: WhatIfResponse;
  explanation: ExplanationResponse;
}

export interface SavedExamples {
  format_version: 1;
  generated_at_utc: string;
  model: ModelInfo;
  examples: SavedExample[];
}

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

/** Returns the document if it has the exported shape, otherwise null. */
export function parseSavedExamples(raw: unknown): SavedExamples | null {
  if (!isObject(raw) || raw.format_version !== 1 || typeof raw.generated_at_utc !== "string") return null;
  if (!isObject(raw.model) || typeof raw.model.artifact_id !== "string") return null;
  if (!Array.isArray(raw.examples) || raw.examples.length === 0) return null;
  const ok = raw.examples.every(
    (e) =>
      isObject(e) &&
      typeof e.id === "string" &&
      typeof e.title === "string" &&
      isObject(e.record) &&
      isObject(e.prediction) &&
      Array.isArray(e.prediction.probabilities) &&
      isObject(e.what_if) &&
      Array.isArray(e.what_if.points) &&
      isObject(e.explanation) &&
      Array.isArray(e.explanation.explanations),
  );
  return ok ? (raw as unknown as SavedExamples) : null;
}

export function savedExampleLabel(doc: SavedExamples): string {
  return `Saved example — computed from model ${doc.model.artifact_id}, not live`;
}

const files = import.meta.glob("./saved-examples.json", { eager: true, import: "default" });

export const SAVED_EXAMPLES: SavedExamples | null = parseSavedExamples(Object.values(files)[0]);
