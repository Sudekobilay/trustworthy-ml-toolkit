import { useState, type FormEvent } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useSearchParams } from "react-router-dom";
import type { EChartsOption } from "echarts";
import { AlertTriangle, CheckCircle2, Send } from "lucide-react";
import { useDrift, usePerformance } from "../api/hooks";
import { useSettings } from "../api/SettingsContext";
import type { FeedbackResponse } from "../api/types";
import { IS_DEMO } from "../config";
import { Badge, Sha } from "../components/Badges";
import { Card, Kpi, PageHeader } from "../components/Card";
import { Chart, token } from "../components/Chart";
import { fmtNumber, fmtPercent } from "../components/format";
import { KeyValue } from "../components/KeyValue";
import { ErrorMessage, QueryView, Unavailable } from "../components/Status";

const WINDOWS = [100, 500, 1000, 5000, 10000];

function Sufficiency({ reliable, have, need }: { reliable: boolean; have: number; need: number }) {
  return reliable ? (
    <Badge tone="success" icon={<CheckCircle2 className="icon" aria-hidden />}>
      Enough data ({have} ≥ {need})
    </Badge>
  ) : (
    <div className="state state-warning" role="note">
      <AlertTriangle className="icon" aria-hidden />
      <span>
        Not enough data yet: {have} of at least {need} records. Values below are shown only where the backend computed them.
      </span>
    </div>
  );
}

/** Levels from core_engine/ml_engine/drift.py psi_level: stable < 0.1 ≤ warning < 0.25 ≤ drift. */
function levelTone(level: string | null | undefined) {
  if (level === "drift") return "critical" as const;
  if (level === "warning") return "warning" as const;
  if (level === "stable") return "success" as const;
  return "neutral" as const;
}

function DriftCard({ last }: { last: number }) {
  const drift = useDrift(last);
  return (
    <Card title="Drift" hint="PSI against the validation reference, computed on request" id="drift">
      <QueryView
        query={drift}
        title="Drift"
        notFound={<Unavailable title="Drift monitoring" reason="No drift reference is configured (ML_DRIFT_REFERENCE_DIR)." />}
      >
        {(d) => {
          const features = Object.entries(d.features ?? {}).sort((a, b) => b[1].psi - a[1].psi);
          const muted = token("--color-text-muted", "#6b7280");
          const option: EChartsOption = {
            tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
            grid: { left: 8, right: 24, top: 8, bottom: 24, containLabel: true },
            xAxis: { type: "value", name: "PSI", nameLocation: "middle", nameGap: 24 },
            yAxis: { type: "category", data: features.map(([n]) => n).reverse() },
            series: [
              {
                type: "bar",
                barMaxWidth: 14,
                data: features.map(([, f]) => f.psi).reverse(),
                markLine: { symbol: "none", label: { show: false }, data: [{ xAxis: 0.1 }, { xAxis: 0.25 }], lineStyle: { type: "dashed", color: muted } },
              },
            ],
          };
          return (
            <div className="stack">
              <Sufficiency reliable={d.reliable} have={d.records} need={d.min_records} />
              <KeyValue
                rows={[
                  ["Requests / records", <span key="r" className="num">{d.requests} / {d.records}</span>],
                  [
                    "Probability PSI",
                    d.probability_psi == null ? "—" : (
                      <span key="p" className="row">
                        <span className="num">{fmtNumber(d.probability_psi)}</span>
                        {d.probability_level && <Badge tone={levelTone(d.probability_level)}>{d.probability_level}</Badge>}
                      </span>
                    ),
                  ],
                  ["OOD score PSI", d.ood ? `${fmtNumber(d.ood.score_psi)} (${d.ood.score_level})` : "—"],
                  ["OOD flag rate", d.ood ? `${fmtPercent(d.ood.current_flag_rate)} now vs ${fmtPercent(d.ood.reference_flag_rate)} reference` : "—"],
                  ["Calibrated reference", d.calibrated ? "yes" : "no"],
                  ["Separated by", d.separated_by],
                  ["Calibration SHA-256", <Sha key="c" value={d.calibration_sha256} />],
                ]}
              />
              {features.length > 0 ? (
                <div className="stack-sm">
                  <h3>Per-feature PSI</h3>
                  <Chart
                    label="Feature PSI; dashed lines at 0.1 and 0.25"
                    option={option}
                    height={Math.max(200, features.length * 22 + 56)}
                    summary={features.map(([n, f]) => `${n}: ${fmtNumber(f.psi)} (${f.level})`).join(", ")}
                  />
                  <p className="note">Dashed lines at PSI 0.1 and 0.25.</p>
                </div>
              ) : (
                <p className="muted small">No per-feature drift (no stored inputs or no feature reference).</p>
              )}
            </div>
          );
        }}
      </QueryView>
    </Card>
  );
}

function PerformanceCard({ last }: { last: number }) {
  const performance = usePerformance(last);
  return (
    <Card title="Performance on labeled predictions" hint="From feedback labels, computed on request" id="perf">
      <QueryView query={performance} title="Performance">
        {(p) => (
          <div className="stack">
            <Sufficiency reliable={p.reliable} have={p.n_labeled} need={p.min_records} />
            <div className="grid">
              <div className="span-4"><Kpi label={`Accuracy @ ${p.threshold}`} value={fmtNumber(p.accuracy)} /></div>
              <div className="span-4"><Kpi label="Brier" value={fmtNumber(p.brier)} /></div>
              <div className="span-4"><Kpi label="ECE" value={fmtNumber(p.ece)} /></div>
            </div>
            <KeyValue
              rows={[
                ["Model SHA-256", <Sha key="m" value={p.model_sha256} />],
                ["Records / labeled", <span key="r" className="num">{p.records} / {p.n_labeled}</span>],
                ["Label coverage", fmtPercent(p.label_coverage)],
                ["Errors", p.errors == null ? "—" : String(p.errors)],
                ["Calibrated", p.calibrated ? "yes" : "no"],
                ["Input storage", p.input_storage.enabled ? `on${p.input_storage.retention_days ? `, ${p.input_storage.retention_days} days retention` : ""}` : "off"],
              ]}
            />
          </div>
        )}
      </QueryView>
    </Card>
  );
}

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

function FeedbackCard() {
  const { request, settings } = useSettings();
  const queryClient = useQueryClient();
  const [requestId, setRequestId] = useState("");
  const [index, setIndex] = useState("0");
  const [label, setLabel] = useState("1");
  const [source, setSource] = useState("");
  const [error, setError] = useState<string | null>(null);
  const mutation = useMutation({
    mutationFn: (body: Record<string, unknown>) => request<FeedbackResponse>("/feedback", { method: "POST", auth: "feedback", body }),
    onSuccess: () => void queryClient.invalidateQueries({ queryKey: ["performance"] }),
  });
  const submit = (event: FormEvent) => {
    event.preventDefault();
    const n = Number(index);
    if (!UUID.test(requestId.trim())) return setError("Enter the request ID (UUID) of a stored prediction.");
    if (!Number.isInteger(n) || n < 0) return setError("Record index must be a whole number ≥ 0.");
    setError(null);
    mutation.mutate({ request_id: requestId.trim(), record_index: n, label: Number(label), ...(source.trim() ? { source: source.trim() } : {}) });
  };
  const blocked = IS_DEMO ? "The static demo has no API to receive labels." : null;
  return (
    <Card title="Record feedback" hint="POST /feedback · the true label for a stored prediction" id="feedback">
      {blocked ? (
        <Unavailable title="Feedback" reason={blocked} />
      ) : (
        <form className="stack" onSubmit={submit} noValidate aria-label="Feedback">
          {!settings.feedbackKey && (
            <p className="note">
              Needs the feedback key (<code>X-Feedback-Key</code>) in Settings.
            </p>
          )}
          <div className="field">
            <label htmlFor="fb-id">Request ID</label>
            <input id="fb-id" className="mono" spellCheck={false} value={requestId} onChange={(e) => setRequestId(e.target.value)} />
          </div>
          <div className="row">
            <div className="field">
              <label htmlFor="fb-index">Record index</label>
              <input id="fb-index" type="number" min={0} step={1} value={index} onChange={(e) => setIndex(e.target.value)} />
            </div>
            <div className="field">
              <label htmlFor="fb-label">True label</label>
              <select id="fb-label" value={label} onChange={(e) => setLabel(e.target.value)}>
                <option value="1">1 (positive)</option>
                <option value="0">0 (negative)</option>
              </select>
            </div>
            <div className="field">
              <label htmlFor="fb-source">Source (optional)</label>
              <input id="fb-source" maxLength={64} value={source} onChange={(e) => setSource(e.target.value)} />
            </div>
          </div>
          {error && <p className="field-error" role="alert">{error}</p>}
          <div className="actions">
            <button type="submit" className="primary" disabled={mutation.isPending}>
              <Send className="icon" aria-hidden />
              {mutation.isPending ? "Sending…" : "Send label"}
            </button>
          </div>
          {mutation.isError && <ErrorMessage error={mutation.error} title="Feedback rejected" />}
          {mutation.data && (
            <Badge tone="success" icon={<CheckCircle2 className="icon" aria-hidden />}>
              Stored as feedback #{mutation.data.id}
            </Badge>
          )}
        </form>
      )}
    </Card>
  );
}

export function MonitoringPage() {
  const [params, setParams] = useSearchParams();
  const requested = Number(params.get("last"));
  const last = WINDOWS.includes(requested) ? requested : 500;
  return (
    <>
      <PageHeader
        title="Monitoring"
        description="Drift and labeled performance are computed when this page asks for them. There is no scheduled job or alerting."
        actions={
          <div className="field">
            <label htmlFor="mon-last">Window (last N predictions)</label>
            <select id="mon-last" value={last} onChange={(e) => setParams({ last: e.target.value })}>
              {WINDOWS.map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
          </div>
        }
      />
      <div className="grid">
        <div className="span-7">
          <DriftCard last={last} />
        </div>
        <div className="span-5 stack">
          <PerformanceCard last={last} />
          <FeedbackCard />
        </div>
      </div>
    </>
  );
}
