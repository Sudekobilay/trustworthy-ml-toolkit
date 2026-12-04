import { Link, useParams, useSearchParams } from "react-router-dom";
import type { EChartsOption } from "echarts";
import { ArrowLeft, Box, Database, FileCode2, GitBranch, Scissors, Server } from "lucide-react";
import { useRun, useRuns } from "../api/hooks";
import type { RunDetail } from "../api/types";
import { IS_DEMO } from "../config";
import { Badge, OnOff, Sha, Verified } from "../components/Badges";
import { Card, PageHeader } from "../components/Card";
import { Chart } from "../components/Chart";
import { FairnessView, MetricsTable } from "../components/Evaluation";
import { fmtNumber, fmtValue } from "../components/format";
import { KeyValue } from "../components/KeyValue";
import { Pager } from "../components/Pager";
import { Empty, QueryView, Unavailable } from "../components/Status";
import { TabPanel, Tabs } from "../components/Tabs";

export function RunsPage() {
  const [params, setParams] = useSearchParams();
  const offset = Math.max(0, Number(params.get("offset")) || 0);
  const query = useRuns({ limit: 20, offset });
  return (
    <>
      <PageHeader title="Training runs" description="Runs in the server's runs folder, with their integrity manifest hash and data lineage." />
      <section className="card" aria-label="Training runs">
        <QueryView query={query} title="Could not load runs">
          {(page) =>
            page.items.length === 0 ? (
              <Empty>No training runs found in the server&apos;s runs folder.</Empty>
            ) : (
              <>
                <div className="table-wrap">
                  <table className="table">
                    <thead>
                      <tr>
                        <th scope="col">Run</th>
                        <th scope="col">Model type</th>
                        <th scope="col">Schema</th>
                        <th scope="col">Status</th>
                        <th scope="col" className="right">Best epoch</th>
                        <th scope="col">Lineage</th>
                        <th scope="col">Model SHA-256</th>
                        <th scope="col">Serving</th>
                      </tr>
                    </thead>
                    <tbody>
                      {page.items.map((r) => (
                        <tr key={r.run_id}>
                          <td><Link to={`/runs/${encodeURIComponent(r.run_id)}`}><code>{r.run_id}</code></Link></td>
                          <td>{r.model_type ?? "—"}</td>
                          <td>{r.schema_name ?? "—"}</td>
                          <td>{r.status ?? "—"}</td>
                          <td className="right">{fmtValue(r.best_epoch)}</td>
                          <td>{r.lineage ? <Badge tone="success">recorded</Badge> : <Badge>none</Badge>}</td>
                          <td><Sha value={r.model_sha256} copy={false} /></td>
                          <td>{r.serving ? <OnOff on onLabel="Serving" /> : ""}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                <Pager
                  total={page.total}
                  limit={page.limit}
                  offset={page.offset}
                  onChange={(o) => setParams(o ? { offset: String(o) } : {})}
                />
              </>
            )
          }
        </QueryView>
      </section>
    </>
  );
}

/** Loss curves from report history entries {epoch, train:{...}, validation:{...}}. */
export function historyOption(history: Array<Record<string, unknown>>): EChartsOption | null {
  const series: Record<string, Array<[number, number]>> = {};
  history.forEach((entry, index) => {
    const epoch = typeof entry.epoch === "number" ? entry.epoch : index + 1;
    for (const [group, metrics] of Object.entries(entry)) {
      if (!metrics || typeof metrics !== "object") continue;
      for (const [metric, value] of Object.entries(metrics as Record<string, unknown>)) {
        if (metric !== "loss" || typeof value !== "number") continue;
        (series[`${group} ${metric}`] ??= []).push([epoch, value]);
      }
    }
  });
  const names = Object.keys(series);
  if (names.length === 0) return null;
  return {
    tooltip: { trigger: "axis" },
    legend: { top: 0 },
    grid: { left: 8, right: 16, top: 32, bottom: 8, containLabel: true },
    xAxis: { type: "value", name: "epoch", minInterval: 1 },
    yAxis: { type: "value", name: "loss", scale: true },
    series: names.map((name) => ({ name, type: "line", showSymbol: false, data: series[name] })),
  };
}

function LineageStep({ icon, title, children }: { icon: React.ReactNode; title: string; children: React.ReactNode }) {
  return (
    <li>
      <span className="timeline-dot" aria-hidden>
        {icon}
      </span>
      <div className="timeline-head">
        <h3>{title}</h3>
      </div>
      {children}
    </li>
  );
}

/** Dataset → schema → split → run → model → serving, from the run's lineage summary. */
function Lineage({ run }: { run: RunDetail }) {
  const l = run.lineage;
  return (
    <>
      {!l && (
        <div className="card-body pb-0">
          <Unavailable title="Data lineage" reason="This run has no lineage record (trained before lineage was recorded, or not from an ingested dataset)." />
        </div>
      )}
      <ol className="timeline">
        <LineageStep icon={<Database className="icon" />} title="Dataset">
          <KeyValue rows={[["Dataset SHA-256", <Sha key="d" value={l?.dataset_sha256} />]]} />
        </LineageStep>
        <LineageStep icon={<FileCode2 className="icon" />} title="Schema">
          <KeyValue rows={[["Schema", run.schema_name ?? "—"], ["Schema SHA-256", <Sha key="s" value={l?.schema_sha256} />]]} />
        </LineageStep>
        <LineageStep icon={<Scissors className="icon" />} title="Split">
          <KeyValue rows={[["Split SHA-256", <Sha key="sp" value={l?.split_sha256} />], ["Group column", run.split_group_column ?? "—"]]} />
        </LineageStep>
        <LineageStep icon={<GitBranch className="icon" />} title="Training run">
          <KeyValue
            rows={[
              ["Run", <code key="r">{run.run_id}</code>],
              ["Integrity manifest", <Verified key="i" value={run.integrity_verified} />],
              ["Best epoch", fmtValue(run.best_epoch)],
            ]}
          />
        </LineageStep>
        <LineageStep icon={<Box className="icon" />} title="Model">
          <KeyValue rows={[["Model SHA-256", <Sha key="m" value={run.model_sha256} />], ["Model type", run.model_type ?? "—"]]} />
        </LineageStep>
        <LineageStep icon={<Server className="icon" />} title="Serving">
          <p className="secondary small">{run.serving ? "This run is the model the API serves now." : "Not served by the API now."}</p>
        </LineageStep>
      </ol>
    </>
  );
}

type RunTab = "lineage" | "metrics" | "config";

export function RunDetailPage() {
  const { runId } = useParams();
  const query = useRun(runId);
  const [params, setParams] = useSearchParams();
  const tab: RunTab = (["lineage", "metrics", "config"] as const).includes(params.get("tab") as RunTab) ? (params.get("tab") as RunTab) : "lineage";
  return (
    <>
      <p className="small">
        <Link to="/runs" className="back-link">
          <ArrowLeft className="icon" aria-hidden /> Training runs
        </Link>
      </p>
      <PageHeader title={<>Run <code>{runId}</code></>} />
      <QueryView query={query} title="Could not load run" notFound={<Unavailable title="Run" reason="Not found in the server's runs folder." />}>
        {(run) => {
          const curve = run.history ? historyOption(run.history) : null;
          return (
            <div className="grid">
              <div className="span-8">
                <section className="card" aria-label="Run details">
                  <Tabs
                    tabs={[
                      { key: "lineage", label: "Lineage" },
                      { key: "metrics", label: "Metrics" },
                      { key: "config", label: "Configuration" },
                    ]}
                    active={tab}
                    onChange={(key) => setParams(key === "lineage" ? {} : { tab: key })}
                    label="Run views"
                    idPrefix="run"
                  />
                  <TabPanel idPrefix="run" tab={tab}>
                    {tab === "lineage" && <Lineage run={run} />}
                    {tab === "metrics" && (
                      <div className="card-body stack">
                        <h3>Evaluation report</h3>
                        {run.evaluation_report ? (
                          <MetricsTable splits={run.evaluation_report.splits} />
                        ) : (
                          <Unavailable title="Evaluation report" reason="No evaluation report found for this run (ML_REPORT_DIR)." />
                        )}
                        <h3>Fairness</h3>
                        {run.fairness ? <FairnessView fairness={run.fairness} /> : <Unavailable title="Fairness summary" reason="Requires an evaluation report." />}
                        <h3>Training history</h3>
                        {curve ? <Chart label="Training and validation loss by epoch" option={curve} /> : <Empty>No training history in this run.</Empty>}
                      </div>
                    )}
                    {tab === "config" && (
                      <div className="card-body stack">
                        {(["model_config", "training_config", "split_config", "environment"] as const).map((key) =>
                          run[key] ? (
                            <div key={key} className="stack-sm">
                              <h3><code>{key}</code></h3>
                              <KeyValue rows={Object.entries(run[key] as Record<string, unknown>).map(([k, v]) => [k, <code key={k}>{fmtValue(v)}</code>])} />
                            </div>
                          ) : null,
                        )}
                        {!run.model_config && !run.training_config && !run.split_config && !run.environment && <Empty>No configuration recorded.</Empty>}
                      </div>
                    )}
                  </TabPanel>
                </section>
              </div>
              <div className="span-4 stack">
                <Card title="Summary" id="run-sum">
                  <KeyValue
                    rows={[
                      ["Integrity", <Verified key="i" value={run.integrity_verified} />],
                      ["Serving now", run.serving ? "yes" : "no"],
                      ["Task", run.task ?? "—"],
                      ["Status", run.status ?? "—"],
                      ["Test evaluated", fmtValue(run.test_evaluated)],
                      ["Imputation record", run.imputation ? "yes" : "no"],
                    ]}
                  />
                </Card>
                <Card title="Calibration" id="run-cal">
                  {run.calibration ? (
                    <KeyValue
                      rows={[
                        ["Method", run.calibration.method],
                        ["Temperature", fmtNumber(run.calibration.temperature, 4)],
                        ["Bundle SHA-256", <Sha key="b" value={run.calibration.bundle_sha256} />],
                      ]}
                    />
                  ) : (
                    <p className="muted small">
                      {IS_DEMO ? "Not part of the static demo." : run.serving ? "The serving model is not calibrated (no ML_CALIBRATION_DIR)." : "Calibration is only reported for the serving run."}
                    </p>
                  )}
                </Card>
              </div>
            </div>
          );
        }}
      </QueryView>
    </>
  );
}
