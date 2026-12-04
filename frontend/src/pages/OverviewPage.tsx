import { Link } from "react-router-dom";
import { useDecisionCounts, useHealth, useModelInfo, useModelReport, usePredictions } from "../api/hooks";
import { ApiError } from "../api/client";
import { TRUST_STATUSES, type Capabilities, type ModelInfo } from "../api/types";
import { IS_DEMO } from "../config";
import { DecisionBadge, OnOff, Sha } from "../components/Badges";
import { Card, Kpi, PageHeader } from "../components/Card";
import { fmtDate, fmtNumber } from "../components/format";
import { KeyValue } from "../components/KeyValue";
import { Empty, ErrorMessage, Loading, QueryView, Unavailable } from "../components/Status";

// Reasons come from the backend configuration table in docs/api.md.
export const CAPABILITY_ROWS: Array<{ key: keyof Capabilities; label: string; off: string }> = [
  { key: "explain_available", label: "Explanations (/explain)", off: "No explanation background; set ML_EXPLAIN_DIR." },
  { key: "what_if_available", label: "What-if (/what-if)", off: "Not supported by the loaded model." },
  { key: "calibration", label: "Calibrated probabilities", off: "No calibration bundle; set ML_CALIBRATION_DIR." },
  { key: "ood", label: "Out-of-distribution flags", off: "No OOD bundle; set ML_OOD_DIR." },
  { key: "imputation", label: "Missing-value imputation", off: "The run has no training-time imputation record; null values are rejected." },
  { key: "evaluation_report", label: "Evaluation report", off: "No report; set ML_REPORT_DIR." },
  { key: "drift_reference", label: "Drift monitoring", off: "No drift reference; set ML_DRIFT_REFERENCE_DIR." },
  { key: "registry", label: "Model registry", off: "No registry; set ML_REGISTRY_PATH." },
];

const DEMO_OFF = "Not part of the static demo.";

function ReportKpis() {
  const report = useModelReport();
  if (report.isError) {
    const error = report.error;
    if (error instanceof ApiError && error.status === 404 && error.kind === "http") {
      return <Unavailable title="Evaluation metrics" reason="No evaluation report for the loaded model (ML_REPORT_DIR)." />;
    }
    return <ErrorMessage error={error} title="Evaluation metrics" />;
  }
  if (!report.data) return <Loading />;
  const test = report.data.splits.test;
  if (!test) return <Unavailable title="Test metrics" reason="The report has no test split." />;
  const note = `Test split, n = ${test.count ?? "—"}`;
  return (
    <div className="grid">
      <div className="span-3"><Kpi label="ROC-AUC" value={fmtNumber(test.roc_auc)} note={note} /></div>
      <div className="span-3"><Kpi label="PR-AUC" value={fmtNumber(test.pr_auc)} note={note} /></div>
      <div className="span-3"><Kpi label="Brier score" value={fmtNumber(test.brier)} note="Lower is better" /></div>
      <div className="span-3"><Kpi label="ECE" value={fmtNumber(test.ece)} note="Expected calibration error" /></div>
    </div>
  );
}

function DecisionDistribution() {
  const { counts, error, isPending } = useDecisionCounts();
  if (error) return <ErrorMessage error={error} title="Decision counts" />;
  if (isPending) return <Loading />;
  const total = TRUST_STATUSES.reduce((sum, s) => sum + counts[s], 0);
  if (total === 0) return <Empty>No predictions recorded yet.</Empty>;
  return (
    <div className="dist">
      {TRUST_STATUSES.map((s) => (
        <div key={s} className="dist-row">
          <Link to={`/predictions?decision=${s}`} aria-label={`Show ${s} predictions`}>
            <DecisionBadge status={s} />
          </Link>
          <div className="dist-track" aria-hidden>
            <div className="dist-fill" style={{ width: `${(counts[s] / total) * 100}%` }} />
          </div>
          <span className="num text-right">{counts[s]}</span>
        </div>
      ))}
      <p className="note">
        Requests containing at least one record with that decision; a request can count under several decisions.
        {IS_DEMO && " Sample data."}
      </p>
    </div>
  );
}

function RecentPredictions() {
  const query = usePredictions({ limit: 10, offset: 0 });
  return (
    <QueryView query={query} title="Recent predictions">
      {(page) =>
        page.items.length === 0 ? (
          <Empty>No predictions recorded yet.</Empty>
        ) : (
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th scope="col">Time</th>
                  <th scope="col">Request</th>
                  <th scope="col">Decisions</th>
                  <th scope="col" className="right">Records</th>
                </tr>
              </thead>
              <tbody>
                {page.items.map((p) => (
                  <tr key={p.request_id}>
                    <td className="num">{fmtDate(p.created_at_utc)}</td>
                    <td>
                      <Link to={`/predictions?id=${p.request_id}`}>
                        <code>{p.request_id.slice(0, 8)}…</code>
                      </Link>
                    </td>
                    <td>
                      <span className="badges">
                        {p.statuses ? [...new Set(p.statuses)].map((s) => <DecisionBadge key={s} status={s} />) : <span className="muted">not recorded</span>}
                      </span>
                    </td>
                    <td className="right">{p.record_count}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )
      }
    </QueryView>
  );
}

function Capabilities({ model }: { model: ModelInfo }) {
  if (!model.capabilities) return <p className="muted">This backend version does not report capabilities.</p>;
  return (
    <ul className="list-plain" aria-label="Capabilities">
      {CAPABILITY_ROWS.map((row) => {
        const on = Boolean(model.capabilities?.[row.key]);
        return (
          <li key={row.key} className="cap-row">
            <div className="stack-sm gap-1">
              <span>{row.label}</span>
              {!on && <span className="reason">{IS_DEMO ? DEMO_OFF : row.off}</span>}
              {on && row.key === "explain_available" && model.capabilities?.explain_method && (
                <span className="reason">Method: {model.capabilities.explain_method}</span>
              )}
            </div>
            <OnOff on={on} onLabel="Available" offLabel="Unavailable" />
          </li>
        );
      })}
    </ul>
  );
}

export function OverviewPage() {
  const health = useHealth();
  const info = useModelInfo();
  return (
    <>
      <PageHeader
        title="Overview"
        description="State of the served model and its recorded predictions. Values are read from the API when the page loads; nothing here updates on its own."
        actions={
          !IS_DEMO && (
            <span className="small muted">
              {health.isError ? "Readiness check failed" : health.data ? `Readiness checked ${new Date(health.dataUpdatedAt).toLocaleTimeString()}` : ""}
            </span>
          )
        }
      />
      <div className="stack">
        {health.isError && <ErrorMessage error={health.error} title="Readiness check failed" />}
        <ReportKpis />
        <div className="grid">
          <div className="span-8 stack">
            <Card title="Trust decisions" hint="From GET /predictions totals per decision" id="dist">
              <DecisionDistribution />
            </Card>
            <Card title="Recent predictions" hint={IS_DEMO ? "Sample data" : "Last 10 requests"} flush id="recent" actions={<Link to="/predictions">Open history</Link>}>
              <RecentPredictions />
            </Card>
          </div>
          <div className="span-4 stack">
            <Card title="Served model" id="model">
              <QueryView query={info} title="Model information">
                {(model) => (
                  <KeyValue
                    rows={[
                      ["Artifact", <code key="a">{model.artifact_id}</code>],
                      ["Model type", model.model_type ?? "—"],
                      ["Schema", model.schema_name ? `${model.schema_name} v${model.schema_version ?? "?"}` : "Legacy fixed format"],
                      ["Schema SHA-256", <Sha key="s" value={model.schema_sha256} />],
                      ["Parameters", model.parameter_count?.toLocaleString() ?? "—"],
                      ["Calibrated", <OnOff key="c" on={model.calibrated} onLabel="Yes" offLabel="No" />],
                    ]}
                  />
                )}
              </QueryView>
            </Card>
            <Card title="Capabilities" hint="Reported by GET /model/info" id="caps">
              <QueryView query={info} title="Capabilities">
                {(model) => <Capabilities model={model} />}
              </QueryView>
            </Card>
          </div>
        </div>
      </div>
    </>
  );
}
