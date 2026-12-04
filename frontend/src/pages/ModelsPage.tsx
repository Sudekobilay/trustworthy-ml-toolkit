import { Link, useParams, useSearchParams } from "react-router-dom";
import { ArrowLeft } from "lucide-react";
import { useModelReport, useRegistryModel, useRegistryModels } from "../api/hooks";
import type { FairnessSummary } from "../api/types";
import { IS_DEMO } from "../config";
import { Badge, OnOff, Sha } from "../components/Badges";
import { Card, PageHeader } from "../components/Card";
import { AbstentionTable, FairnessView, MetricsTable } from "../components/Evaluation";
import { fmtDate, fmtValue } from "../components/format";
import { KeyValue } from "../components/KeyValue";
import { Pager } from "../components/Pager";
import { Empty, QueryView, Unavailable } from "../components/Status";
import { TabPanel, Tabs } from "../components/Tabs";

type Tab = "evaluation" | "fairness" | "registry";
const TABS: Tab[] = ["evaluation", "fairness", "registry"];
const STATUSES = ["registered", "active", "inactive", "retired"];

const noReport = <Unavailable title="Evaluation report" reason="No evaluation report for the loaded model (ML_REPORT_DIR)." />;
const noRegistry = <Unavailable title="Model registry" reason="No registry is configured on the server (ML_REGISTRY_PATH)." />;

function EvaluationTab() {
  const report = useModelReport();
  return (
    <QueryView query={report} title="Evaluation report" notFound={noReport}>
      {(r) => {
        const abstention = Object.entries(r.splits).filter(([, s]) => s.abstention && s.abstention.length > 0);
        return (
          <div className="stack">
            <KeyValue
              rows={[
                ["Bound to model SHA-256", <Sha key="m" value={r.model_sha256} />],
                ["Created", fmtDate(r.created_at_utc)],
              ]}
            />
            <MetricsTable splits={r.splits} />
            {abstention.length > 0 && (
              <div className="stack-sm">
                <h3>Abstention: coverage and accuracy</h3>
                <p className="note">Predictions with a probability within the margin of 0.5 are withheld.</p>
                <AbstentionTable splits={abstention.map(([name, s]) => [name, s.abstention ?? []])} />
              </div>
            )}
          </div>
        );
      }}
    </QueryView>
  );
}

function FairnessTab() {
  const report = useModelReport();
  return (
    <QueryView query={report} title="Fairness" notFound={noReport}>
      {(r) => {
        const fairness: Record<string, FairnessSummary | null | undefined> = Object.fromEntries(
          Object.entries(r.splits).map(([name, s]) => [name, s.fairness]),
        );
        return <FairnessView fairness={fairness} />;
      }}
    </QueryView>
  );
}

function RegistryTab() {
  const [params, setParams] = useSearchParams();
  const offset = Math.max(0, Number(params.get("offset")) || 0);
  const status = STATUSES.includes(params.get("status") ?? "") ? (params.get("status") as string) : "";
  const query = useRegistryModels({ limit: 20, offset, status: status || undefined });
  const set = (key: string, value: string) => {
    const next = new URLSearchParams(params);
    if (value) next.set(key, value);
    else next.delete(key);
    if (key !== "offset") next.delete("offset");
    setParams(next);
  };
  return (
    <div className="stack">
      <div className="row">
        <div className="field">
          <label htmlFor="reg-status">Status</label>
          <select id="reg-status" value={status} onChange={(e) => set("status", e.target.value)}>
            <option value="">Any</option>
            {STATUSES.map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
        </div>
      </div>
      <QueryView query={query} title="Could not load registry" notFound={noRegistry}>
        {(page) =>
          page.items.length === 0 ? (
            <Empty>No registered models{status ? ` with status ${status}` : ""}.</Empty>
          ) : (
            <div className="card">
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th scope="col">Model SHA-256</th>
                      <th scope="col">Run</th>
                      <th scope="col">Status</th>
                      <th scope="col">Serving</th>
                    </tr>
                  </thead>
                  <tbody>
                    {page.items.map((m) => (
                      <tr key={m.model_sha256}>
                        <td>
                          <Link to={`/models/${m.model_sha256}`}>
                            <code>{m.model_sha256.slice(0, 12)}…</code>
                          </Link>
                        </td>
                        <td>{m.run_id ? <Link to={`/runs/${encodeURIComponent(m.run_id)}`}>{m.run_id}</Link> : "—"}</td>
                        <td>{m.status ? <Badge tone={m.status === "active" ? "success" : "neutral"}>{m.status}</Badge> : "—"}</td>
                        <td>{m.serving ? <OnOff on onLabel="Serving" /> : ""}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <Pager total={page.total} limit={page.limit} offset={page.offset} onChange={(o) => set("offset", o ? String(o) : "")} />
            </div>
          )
        }
      </QueryView>
      <p className="note">Read-only. Promotion and retirement are done with the promotion gate CLI, not from the console.</p>
    </div>
  );
}

export function ModelsPage() {
  const [params, setParams] = useSearchParams();
  const tab: Tab = TABS.includes(params.get("tab") as Tab) ? (params.get("tab") as Tab) : "evaluation";
  return (
    <>
      <PageHeader
        title="Models & evaluation"
        description="Evaluation report and fairness of the served model, and the model registry."
        actions={IS_DEMO && <Badge tone="warning">Measured Adult results</Badge>}
      />
      <section className="card" aria-label="Models">
        <Tabs
          tabs={[
            { key: "evaluation", label: "Evaluation" },
            { key: "fairness", label: "Fairness" },
            { key: "registry", label: "Registry" },
          ]}
          active={tab}
          onChange={(key) => setParams(key === "evaluation" ? {} : { tab: key })}
          label="Model views"
          idPrefix="models"
        />
        <div className="card-body">
          <TabPanel idPrefix="models" tab={tab}>
            {tab === "evaluation" && <EvaluationTab />}
            {tab === "fairness" && <FairnessTab />}
            {tab === "registry" && <RegistryTab />}
          </TabPanel>
        </div>
      </section>
    </>
  );
}

export function ModelDetailPage() {
  const { sha } = useParams();
  const query = useRegistryModel(sha);
  return (
    <>
      <p className="small">
        <Link to="/models?tab=registry" className="back-link">
          <ArrowLeft className="icon" aria-hidden /> Registry
        </Link>
      </p>
      <PageHeader title={<>Model <code>{sha?.slice(0, 12)}…</code></>} />
      <QueryView query={query} title="Could not load model" notFound={<Unavailable title="Model" reason="Not registered, or no registry is configured." />}>
        {(m) => (
          <div className="stack">
            <Card title="Registry entry" id="entry">
              <KeyValue
                rows={[
                  ["Model SHA-256", <Sha key="s" value={m.model_sha256} chars={64} />],
                  ["Status", m.status ?? "—"],
                  ["Serving now", m.serving ? "yes" : "no"],
                  ["Run", m.run_id ? <Link key="r" to={`/runs/${encodeURIComponent(m.run_id)}`}>{m.run_id}</Link> : "—"],
                  ...(m.lineage ? Object.entries(m.lineage).map(([k, v]) => [k, typeof v === "string" && v.length === 64 ? <Sha key={k} value={v} /> : fmtValue(v)] as [string, React.ReactNode]) : []),
                ]}
              />
            </Card>
            <Card title="Events" flush id="events">
              {m.events.length === 0 ? <Empty>No events.</Empty> : <EventTable events={m.events} />}
            </Card>
          </div>
        )}
      </QueryView>
    </>
  );
}

function EventTable({ events }: { events: Array<Record<string, unknown>> }) {
  const keys = Array.from(new Set(events.flatMap((e) => Object.keys(e)))).filter((k) => k !== "model_sha256");
  return (
    <div className="table-wrap">
      <table className="table compact">
        <thead>
          <tr>
            {keys.map((k) => (
              <th key={k} scope="col">{k}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {events.map((e, i) => (
            <tr key={i}>
              {keys.map((k) => (
                <td key={k}>{/time|_at/.test(k) && typeof e[k] === "string" ? fmtDate(e[k] as string) : fmtValue(e[k])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
