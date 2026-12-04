import { useMemo, useState, type FormEvent } from "react";
import { useSearchParams } from "react-router-dom";
import { createColumnHelper, flexRender, getCoreRowModel, useReactTable } from "@tanstack/react-table";
import { Filter, X } from "lucide-react";
import { usePredictions } from "../api/hooks";
import { TRUST_STATUSES, type PredictionSummary, type TrustStatus } from "../api/types";
import { IS_DEMO } from "../config";
import { SAMPLE_NOTICE } from "../demo/fixtures";
import { Badge, DecisionBadge, Sha, decisionLabel } from "../components/Badges";
import { PageHeader } from "../components/Card";
import { EvidencePanel } from "../components/EvidencePanel";
import { fmtDate } from "../components/format";
import { Pager } from "../components/Pager";
import { Empty, ErrorMessage, Loading } from "../components/Status";

interface Filters {
  decision: "" | TrustStatus;
  model_sha256: string;
  since: string;
  until: string;
  limit: number;
}

const EMPTY: Filters = { decision: "", model_sha256: "", since: "", until: "", limit: 20 };
const LIMITS = [10, 20, 50, 100];

/** datetime-local value → ISO with zone (backend requires a time zone). */
export function toIso(local: string): string | undefined {
  if (!local) return undefined;
  const date = new Date(local);
  return Number.isNaN(date.getTime()) ? undefined : date.toISOString();
}

/** Filters live in the URL so a filtered view can be shared or reloaded. */
function readFilters(params: URLSearchParams): Filters {
  const decision = params.get("decision") ?? "";
  const limit = Number(params.get("limit"));
  return {
    decision: (TRUST_STATUSES as string[]).includes(decision) ? (decision as TrustStatus) : "",
    model_sha256: params.get("model") ?? "",
    since: params.get("since") ?? "",
    until: params.get("until") ?? "",
    limit: LIMITS.includes(limit) ? limit : EMPTY.limit,
  };
}

function writeFilters(params: URLSearchParams, filters: Filters): URLSearchParams {
  const next = new URLSearchParams(params);
  const set = (key: string, value: string) => (value ? next.set(key, value) : next.delete(key));
  set("decision", filters.decision);
  set("model", filters.model_sha256);
  set("since", filters.since);
  set("until", filters.until);
  set("limit", filters.limit === EMPTY.limit ? "" : String(filters.limit));
  next.delete("offset");
  return next;
}

const column = createColumnHelper<PredictionSummary>();

export function PredictionsPage() {
  const [params, setParams] = useSearchParams();
  const filters = readFilters(params);
  const offset = Math.max(0, Number(params.get("offset")) || 0);
  const selected = params.get("id");
  const [draft, setDraft] = useState<Filters>(filters);
  const [formError, setFormError] = useState<string | null>(null);

  const setParam = (key: string, value: string | null) => {
    const next = new URLSearchParams(params);
    if (value) next.set(key, value);
    else next.delete(key);
    setParams(next, { replace: key === "id" });
  };

  const query = usePredictions({
    limit: filters.limit,
    offset,
    decision: filters.decision || undefined,
    model_sha256: filters.model_sha256 || undefined,
    since: toIso(filters.since),
    until: toIso(filters.until),
  });

  const columns = useMemo(
    () => [
      column.accessor("created_at_utc", { header: "Time", cell: (c) => <span className="num">{fmtDate(c.getValue())}</span> }),
      column.accessor("request_id", { header: "Request", cell: (c) => <code>{c.getValue().slice(0, 8)}…</code> }),
      column.accessor("statuses", {
        header: "Decisions",
        cell: (c) => {
          const statuses = c.getValue();
          if (!statuses) return <span className="muted">not recorded</span>;
          const counts = new Map<TrustStatus, number>();
          statuses.forEach((s) => counts.set(s, (counts.get(s) ?? 0) + 1));
          return (
            <span className="badges">
              {[...counts].map(([s, n]) => (
                <span key={s} className="row gap-1">
                  <DecisionBadge status={s} />
                  {n > 1 && <span className="small muted">×{n}</span>}
                </span>
              ))}
            </span>
          );
        },
      }),
      column.accessor("artifact_id", { header: "Artifact", cell: (c) => <code>{c.getValue()}</code> }),
      column.accessor("model_sha256", { header: "Model", cell: (c) => <Sha value={c.getValue()} copy={false} /> }),
      column.accessor("calibrated", { header: "Calibrated", cell: (c) => (c.getValue() ? "yes" : "no") }),
      column.accessor("record_count", { header: "Records", meta: { right: true } }),
    ],
    [],
  );

  const table = useReactTable({
    data: query.data?.items ?? [],
    columns,
    getCoreRowModel: getCoreRowModel(),
    getRowId: (row) => row.request_id,
  });

  const apply = (event: FormEvent) => {
    event.preventDefault();
    if (draft.model_sha256 && !/^[0-9a-f]{64}$/.test(draft.model_sha256)) {
      setFormError("Model SHA-256 must be 64 lowercase hex characters.");
      return;
    }
    setFormError(null);
    setParams(writeFilters(params, draft));
  };
  const clear = () => {
    setDraft(EMPTY);
    setFormError(null);
    setParams(writeFilters(params, EMPTY));
  };
  const filtered = Boolean(filters.decision || filters.model_sha256 || filters.since || filters.until);

  return (
    <>
      <PageHeader
        title="Prediction history"
        description="Every traced request, newest first. Select a row to open its evidence chain."
        actions={IS_DEMO && <Badge tone="warning">{SAMPLE_NOTICE}</Badge>}
      />
      <div className={selected ? "with-panel" : ""}>
        <section className="card" aria-label="Predictions">
          <form className="filter-bar" onSubmit={apply} aria-label="Filters">
            <div className="field">
              <label htmlFor="flt-decision">Decision</label>
              <select id="flt-decision" value={draft.decision} onChange={(e) => setDraft({ ...draft, decision: e.target.value as Filters["decision"] })}>
                <option value="">Any</option>
                {TRUST_STATUSES.map((s) => (
                  <option key={s} value={s}>
                    {decisionLabel(s)}
                  </option>
                ))}
              </select>
            </div>
            <div className="field grow">
              <label htmlFor="flt-sha">Model SHA-256</label>
              <input id="flt-sha" value={draft.model_sha256} spellCheck={false} placeholder="64 hex characters" onChange={(e) => setDraft({ ...draft, model_sha256: e.target.value.trim() })} />
            </div>
            <div className="field">
              <label htmlFor="flt-since">Since (local time)</label>
              <input id="flt-since" type="datetime-local" value={draft.since} onChange={(e) => setDraft({ ...draft, since: e.target.value })} />
            </div>
            <div className="field">
              <label htmlFor="flt-until">Until (exclusive)</label>
              <input id="flt-until" type="datetime-local" value={draft.until} onChange={(e) => setDraft({ ...draft, until: e.target.value })} />
            </div>
            <div className="field">
              <label htmlFor="flt-limit">Rows</label>
              <select id="flt-limit" value={draft.limit} onChange={(e) => setDraft({ ...draft, limit: Number(e.target.value) })}>
                {LIMITS.map((n) => (
                  <option key={n} value={n}>
                    {n}
                  </option>
                ))}
              </select>
            </div>
            <div className="actions">
              <button type="submit" className="primary">
                <Filter className="icon" aria-hidden />
                Apply
              </button>
              <button type="button" onClick={clear}>
                <X className="icon" aria-hidden />
                Clear
              </button>
            </div>
            {formError && <p className="field-error" role="alert">{formError}</p>}
          </form>
          {query.isError && (
            <div className="card-body">
              <ErrorMessage error={query.error} title="Could not load predictions" />
            </div>
          )}
          {query.isPending && (
            <div className="card-body">
              <Loading />
            </div>
          )}
          {query.data && query.data.items.length === 0 && (
            <Empty action={filtered ? <button type="button" onClick={clear}>Clear filters</button> : undefined}>
              {filtered ? "No predictions match these filters." : "No predictions recorded yet."}
            </Empty>
          )}
          {query.data && query.data.items.length > 0 && (
            <>
              <div className="table-wrap">
                <table className="table clickable">
                  <caption className="sr-only">Stored predictions, newest first. Select a row to open its evidence chain.</caption>
                  <thead>
                    {table.getHeaderGroups().map((group) => (
                      <tr key={group.id}>
                        {group.headers.map((header) => (
                          <th key={header.id} scope="col" className={(header.column.columnDef.meta as { right?: boolean } | undefined)?.right ? "right" : undefined}>
                            {flexRender(header.column.columnDef.header, header.getContext())}
                          </th>
                        ))}
                      </tr>
                    ))}
                  </thead>
                  <tbody>
                    {table.getRowModel().rows.map((row) => (
                      <tr
                        key={row.id}
                        tabIndex={0}
                        aria-selected={selected === row.id}
                        className={selected === row.id ? "selected" : ""}
                        onClick={() => setParam("id", row.id)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            setParam("id", row.id);
                          }
                        }}
                      >
                        {row.getVisibleCells().map((cell) => (
                          <td key={cell.id} className={(cell.column.columnDef.meta as { right?: boolean } | undefined)?.right ? "right" : undefined}>
                            {flexRender(cell.column.columnDef.cell, cell.getContext())}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <Pager total={query.data.total} limit={query.data.limit} offset={query.data.offset} onChange={(o) => setParam("offset", o ? String(o) : null)} />
            </>
          )}
        </section>
        {selected && <EvidencePanel requestId={selected} onClose={() => setParam("id", null)} />}
      </div>
    </>
  );
}
