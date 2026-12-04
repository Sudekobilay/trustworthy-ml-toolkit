import { useState, type FormEvent } from "react";
import { useMutation } from "@tanstack/react-query";
import { useSearchParams } from "react-router-dom";
import { Play, RotateCcw, Sigma, SlidersHorizontal } from "lucide-react";
import { useModelInfo, useModelSchema } from "../api/hooks";
import { useSettings } from "../api/SettingsContext";
import type {
  ExplanationResponse,
  InputRecord,
  ModelInfo,
  ModelSchema,
  PredictionResponse,
  WhatIfResponse,
} from "../api/types";
import { IS_DEMO } from "../config";
import { SAVED_EXAMPLES, savedExampleLabel, type SavedExamples } from "../demo/savedExamples";
import { Badge, DecisionBadge, OnOff, Sha } from "../components/Badges";
import { Card, PageHeader } from "../components/Card";
import { ContributionView } from "../components/Contributions";
import { FeatureForm, FieldInput } from "../components/FeatureForm";
import { buildRecord, convertValue, initialValues, type RawValues } from "../components/formModel";
import { fmtNumber, fmtPercent, fmtValue } from "../components/format";
import { KeyValue } from "../components/KeyValue";
import { Empty, ErrorMessage, QueryView, Unavailable } from "../components/Status";
import { TabPanel, Tabs } from "../components/Tabs";

type Tab = "result" | "what-if" | "explanation";
const TAB_KEYS: Tab[] = ["result", "what-if", "explanation"];
const DEMO_REASON = "The static demo has no model server. Run the API locally to make predictions.";

export function PredictPage() {
  const schema = useModelSchema();
  const info = useModelInfo();
  return (
    <>
      <PageHeader
        title="Predict"
        description={
          <>
            The form is generated from <code>GET /model/schema</code>. Every prediction is traced by the backend and appears
            in Prediction history.
          </>
        }
      />
      <QueryView query={schema} title="Input schema">
        {(s) =>
          IS_DEMO && SAVED_EXAMPLES ? (
            <SavedExamplesView doc={SAVED_EXAMPLES} />
          ) : (
            <PredictWorkbench schema={s} info={info.data} />
          )
        }
      </QueryView>
    </>
  );
}

function PredictWorkbench({ schema, info }: { schema: ModelSchema; info: ModelInfo | undefined }) {
  const { request } = useSettings();
  const [tab, setTab] = usePredictTab();
  const caps = info?.capabilities;
  const explainOn = IS_DEMO ? false : caps ? caps.explain_available : true;
  const whatIfOn = IS_DEMO ? false : caps ? caps.what_if_available : true;

  const [values, setValues] = useState<RawValues>(() => initialValues(schema));
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [feature, setFeature] = useState(schema.fields[0]?.name ?? "");
  const [newRaw, setNewRaw] = useState<string>(() => initialValues(schema)[schema.fields[0]?.name ?? ""] ?? "");
  const [newError, setNewError] = useState<string | undefined>();
  const featureField = schema.fields.find((f) => f.name === feature);

  const predict = useMutation({
    mutationFn: (record: InputRecord) =>
      request<PredictionResponse>("/predict", { method: "POST", auth: "predict", body: { records: [record] } }),
  });
  const explain = useMutation({
    mutationFn: (records: InputRecord[]) =>
      request<ExplanationResponse>("/explain", { method: "POST", auth: "predict", body: { records } }),
  });
  const whatIf = useMutation({
    mutationFn: (body: { record: InputRecord; feature: string; values: unknown[] }) =>
      request<WhatIfResponse>("/what-if", { method: "POST", auth: "predict", body }),
  });

  const currentRecord = (): InputRecord | null => {
    const { record, errors: found } = buildRecord(schema, values);
    setErrors(found);
    return Object.keys(found).length ? null : record;
  };

  const submit = (event: FormEvent) => {
    event.preventDefault();
    const record = currentRecord();
    if (!record) return;
    setTab("result");
    predict.mutate(record);
  };

  const runExplain = () => {
    const record = currentRecord();
    if (record) explain.mutate([record]);
  };

  const runWhatIf = () => {
    if (!featureField) return;
    const record = currentRecord();
    const converted = convertValue({ ...featureField, accepts_null: false }, newRaw);
    if ("error" in converted) {
      setNewError(converted.error);
      return;
    }
    setNewError(undefined);
    if (record) whatIf.mutate({ record, feature, values: [converted.value] });
  };

  return (
    <div className="grid">
      <div className="span-5">
        <Card
          title="Input record"
          id="predict-form"
          hint={
            <>
              {schema.schema_name ? `Schema ${schema.schema_name} v${schema.schema_version ?? "?"}` : "Legacy fixed format"}
              {" · "}
              {schema.imputation ? "Leave a nullable field empty to send null (imputed)." : "Every field is required."}
            </>
          }
        >
          <form className="stack" onSubmit={submit} noValidate aria-label="Input record">
            <FeatureForm schema={schema} values={values} onChange={setValues} errors={errors} idPrefix="predict" />
            {IS_DEMO && <Unavailable title="Predict" reason={DEMO_REASON} />}
            <div className="actions">
              <button type="submit" className="primary" disabled={IS_DEMO || predict.isPending}>
                <Play className="icon" aria-hidden />
                {predict.isPending ? "Predicting…" : "Predict"}
              </button>
              <button
                type="button"
                onClick={() => {
                  setValues(initialValues(schema));
                  setErrors({});
                  predict.reset();
                  explain.reset();
                  whatIf.reset();
                }}
              >
                <RotateCcw className="icon" aria-hidden />
                Reset
              </button>
            </div>
          </form>
        </Card>
      </div>
      <div className="span-7">
        <section className="card" aria-label="Prediction output">
          <Tabs tabs={OUTPUT_TABS} active={tab} onChange={setTab} label="Prediction output" idPrefix="predict" />
          <div className="card-body">
            {tab === "result" && (
              <TabPanel idPrefix="predict" tab="result">
                <div aria-live="polite">
                  {predict.isError && <ErrorMessage error={predict.error} title="Prediction failed" />}
                  {!predict.data && !predict.isError && <Empty>Fill in the record and select Predict.</Empty>}
                  {predict.data && <PredictionResult result={predict.data} ood={caps?.ood} />}
                </div>
              </TabPanel>
            )}
            {tab === "what-if" && (
              <TabPanel idPrefix="predict" tab="what-if">
                {!whatIfOn ? (
                  <Unavailable title="What-if" reason={IS_DEMO ? DEMO_REASON : "The loaded model does not support what-if."} />
                ) : (
                  <div className="stack">
                    <p className="secondary">Change one feature of the record on the left and compare the predicted probability.</p>
                    <div className="row align-end">
                      <div className="field">
                        <label htmlFor="whatif-feature">Feature to change</label>
                        <select
                          id="whatif-feature"
                          value={feature}
                          onChange={(event) => {
                            setFeature(event.target.value);
                            setNewRaw(values[event.target.value] ?? "");
                            setNewError(undefined);
                          }}
                        >
                          {schema.fields.map((f) => (
                            <option key={f.name} value={f.name}>
                              {f.name}
                            </option>
                          ))}
                        </select>
                      </div>
                      {featureField && (
                        <FieldInput
                          field={{ ...featureField, accepts_null: false }}
                          idPrefix="whatif-value"
                          value={newRaw}
                          onChange={setNewRaw}
                          error={newError}
                        />
                      )}
                      <button type="button" onClick={runWhatIf} disabled={whatIf.isPending}>
                        <SlidersHorizontal className="icon" aria-hidden />
                        {whatIf.isPending ? "Comparing…" : "Compare"}
                      </button>
                    </div>
                    {whatIf.isError && <ErrorMessage error={whatIf.error} title="What-if failed" />}
                    {whatIf.data && <WhatIfTable result={whatIf.data} />}
                  </div>
                )}
              </TabPanel>
            )}
            {tab === "explanation" && (
              <TabPanel idPrefix="predict" tab="explanation">
                {!explainOn ? (
                  <Unavailable
                    title="Explanations"
                    reason={IS_DEMO ? DEMO_REASON : "The server has no explanation background (ML_EXPLAIN_DIR)."}
                  />
                ) : (
                  <div className="stack">
                    <div className="row">
                      <button type="button" className="primary" onClick={runExplain} disabled={explain.isPending}>
                        <Sigma className="icon" aria-hidden />
                        {explain.isPending ? "Explaining…" : "Explain record"}
                      </button>
                      <span className="note">Shapley values for the record on the left{caps?.explain_method ? ` (${caps.explain_method})` : ""}.</span>
                    </div>
                    {explain.isError && <ErrorMessage error={explain.error} title="Explanation failed" />}
                    {explain.data && <ContributionView result={explain.data} />}
                  </div>
                )}
              </TabPanel>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}

function usePredictTab(): [Tab, (next: Tab) => void] {
  const [params, setParams] = useSearchParams();
  const tab: Tab = TAB_KEYS.includes(params.get("tab") as Tab) ? (params.get("tab") as Tab) : "result";
  const setTab = (next: Tab) => {
    const p = new URLSearchParams(params);
    if (next === "result") p.delete("tab");
    else p.set("tab", next);
    setParams(p, { replace: true });
  };
  return [tab, setTab];
}

const OUTPUT_TABS = [
  { key: "result" as const, label: "Result" },
  { key: "what-if" as const, label: "What-if" },
  { key: "explanation" as const, label: "Explanation" },
];

/** Demo only: stored API responses for fixed records; no free input. */
function SavedExamplesView({ doc }: { doc: SavedExamples }) {
  const [tab, setTab] = usePredictTab();
  const [selectedId, setSelectedId] = useState(doc.examples[0].id);
  const example = doc.examples.find((e) => e.id === selectedId) ?? doc.examples[0];
  const label = savedExampleLabel(doc);
  return (
    <div className="grid">
      <div className="span-5">
        <Card title="Saved examples" id="saved-examples" hint={<>Exported {doc.generated_at_utc}</>}>
          <div className="stack">
            <Badge tone="warning">{label}</Badge>
            <fieldset className="stack-sm">
              <legend>Choose an example</legend>
              {doc.examples.map((e) => (
                <label key={e.id} className="row">
                  <input
                    type="radio"
                    name="saved-example"
                    value={e.id}
                    checked={e.id === example.id}
                    onChange={() => setSelectedId(e.id)}
                  />
                  {e.title}
                </label>
              ))}
            </fieldset>
            <KeyValue rows={Object.entries(example.record).map(([k, v]) => [k, fmtValue(v)])} />
            <p className="note">The static demo does not accept new input. Run the API locally to predict other records.</p>
          </div>
        </Card>
      </div>
      <div className="span-7">
        <section className="card" aria-label="Prediction output">
          <Tabs tabs={OUTPUT_TABS} active={tab} onChange={setTab} label="Prediction output" idPrefix="predict" />
          <div className="card-body stack">
            <p className="note">{label}</p>
            {tab === "result" && (
              <TabPanel idPrefix="predict" tab="result">
                <PredictionResult result={example.prediction} ood={doc.model.capabilities?.ood} />
              </TabPanel>
            )}
            {tab === "what-if" && (
              <TabPanel idPrefix="predict" tab="what-if">
                <WhatIfTable result={example.what_if} />
              </TabPanel>
            )}
            {tab === "explanation" && (
              <TabPanel idPrefix="predict" tab="explanation">
                <ContributionView result={example.explanation} />
              </TabPanel>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}

function WhatIfTable({ result }: { result: WhatIfResponse }) {
  return (
    <div className="stack-sm" aria-live="polite">
      <h3>What-if: {result.feature}</h3>
      <div className="table-wrap">
        <table className="table">
          <thead>
            <tr>
              <th scope="col">Value</th>
              <th scope="col" className="right">Probability</th>
              <th scope="col" className="right">Change</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>{fmtValue(result.original_value)} <span className="muted">(original)</span></td>
              <td className="right">{fmtPercent(result.original_probability)}</td>
              <td className="right">—</td>
            </tr>
            {result.points.map((p, i) => (
              <tr key={i}>
                <td>{fmtValue(p.value)}</td>
                <td className="right">{fmtPercent(p.probability)}</td>
                <td className="right">
                  {p.change >= 0 ? "+" : "−"}
                  {fmtPercent(Math.abs(p.change), 2)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {result.imputed_features && result.imputed_features.length > 0 && (
        <p className="note">Imputed: {result.imputed_features.join(", ")}</p>
      )}
    </div>
  );
}

export function PredictionResult({ result, ood }: { result: PredictionResponse; ood?: boolean }) {
  const probability = result.probabilities[0];
  const status = result.trust?.statuses[0];
  const imputed = result.imputed_features?.[0] ?? [];
  return (
    <>
      <div className="big-number">
        <span className="kpi-label">Probability (positive class)</span>
        <span className="value">{fmtPercent(probability, 1)}</span>
      </div>
      <KeyValue
        rows={[
          ["Trust decision", status ? <DecisionBadge status={status} /> : <span className="muted">Not reported</span>],
          ["Calibrated", <OnOff key="c" on={result.calibrated} onLabel="Yes" offLabel="No" />],
          [
            "Out of distribution",
            result.ood ? (
              <span key="o">
                {result.ood.flagged[0] ? "Flagged" : "Not flagged"} (score {fmtNumber(result.ood.scores[0])}, threshold{" "}
                {fmtNumber(result.ood.threshold)}, {result.ood.method})
              </span>
            ) : (
              <span className="muted">{ood === false ? "Unavailable (no OOD bundle)" : "Not reported"}</span>
            ),
          ],
          ["Imputed features", imputed.length ? imputed.join(", ") : result.imputed_features ? "None" : "—"],
          [
            "Trust policy",
            result.trust
              ? `${result.trust.policy} (abstain < ${result.trust.abstain_margin}, reliable ≥ ${result.trust.reliable_margin} margin)`
              : "—",
          ],
          ["Request ID", <Sha key="r" value={result.request_id} chars={36} />],
          ["Artifact", <code key="a">{result.artifact_id}</code>],
        ]}
      />
    </>
  );
}
