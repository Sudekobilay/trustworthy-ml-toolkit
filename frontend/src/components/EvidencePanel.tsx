import { useEffect, useRef } from "react";
import { Link } from "react-router-dom";
import { useMutation } from "@tanstack/react-query";
import { Box, Clock, FileInput, Gavel, Radar, Sigma, X } from "lucide-react";
import { useModelInfo, useModelSchema, usePredictionTrace, useRegistryModel, useRun } from "../api/hooks";
import { ApiError } from "../api/client";
import { useSettings } from "../api/SettingsContext";
import type { ExplanationResponse, InputRecord, PredictionTrace } from "../api/types";
import { IS_DEMO } from "../config";
import { SAMPLE_NOTICE } from "../demo/fixtures";
import { Badge, DecisionBadge, OnOff, Sha, Verified } from "./Badges";
import { fmtDate, fmtNumber, fmtPercent, fmtValue } from "./format";
import { KeyValue } from "./KeyValue";
import { ContributionView } from "./Contributions";
import { ErrorMessage, Loading, Unavailable } from "./Status";
import { decodeStoredInput, type StoredInput } from "./storedInputs";

function Step({ icon, title, aside, children }: { icon: React.ReactNode; title: string; aside?: React.ReactNode; children: React.ReactNode }) {
  return (
    <li>
      <span className="timeline-dot" aria-hidden>
        {icon}
      </span>
      <div className="timeline-head">
        <h3>{title}</h3>
        {aside}
      </div>
      {children}
    </li>
  );
}

function DecisionStep({ trace }: { trace: PredictionTrace }) {
  return (
    <div className="table-wrap">
      <table className="table compact">
        <thead>
          <tr>
            <th scope="col">#</th>
            <th scope="col" className="right">Probability</th>
            <th scope="col">Decision</th>
          </tr>
        </thead>
        <tbody>
          {trace.probabilities.map((p, i) => (
            <tr key={i}>
              <td className="num">{i}</td>
              <td className="right">{fmtPercent(p)}</td>
              <td>{trace.trust?.statuses[i] ? <DecisionBadge status={trace.trust.statuses[i]} /> : <span className="muted">not recorded</span>}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">
        {trace.trust
          ? `Policy ${trace.trust.policy}: abstain below margin ${trace.trust.abstain_margin}, reliable from ${trace.trust.reliable_margin}.`
          : "This older record has no trust policy."}
      </p>
    </div>
  );
}

function ModelStep({ trace }: { trace: PredictionTrace }) {
  const registry = useRegistryModel(IS_DEMO ? null : trace.model_sha256);
  const run = useRun(trace.artifact_id);
  return (
    <div className="stack-sm">
      <KeyValue
        rows={[
          ["Model SHA-256", <Sha key="m" value={trace.model_sha256} />],
          ["Artifact", <code key="a">{trace.artifact_id}</code>],
          ["Calibrated", <OnOff key="c" on={trace.calibrated} onLabel="Yes" offLabel="No" />],
          ["Calibration SHA-256", <Sha key="cs" value={trace.calibration_sha256} />],
          [
            "Registry",
            !trace.model_sha256 ? (
              <span className="muted">No model hash in this record</span>
            ) : IS_DEMO ? (
              <span className="muted">Not in the static demo</span>
            ) : registry.isPending ? (
              <span className="muted">Loading…</span>
            ) : registry.isError ? (
              registry.error instanceof ApiError && registry.error.status === 404 && registry.error.kind === "http" ? (
                <span className="muted">Registry entry unavailable: {registry.error.detail ?? "not registered"}</span>
              ) : (
                <span className="muted">{registry.error.message}</span>
              )
            ) : (
              registry.data && (
                <Link key="r" to={`/models/${registry.data.model_sha256}`}>
                  {registry.data.status ?? "registered"}
                  {registry.data.serving ? " · serving" : ""}
                </Link>
              )
            ),
          ],
        ]}
      />
      {run.isPending ? (
        <Loading />
      ) : run.isError ? (
        run.error instanceof ApiError && run.error.status === 404 && run.error.kind === "http" ? (
          <Unavailable title="Training run" reason="This run is not in the server's runs folder." />
        ) : (
          <ErrorMessage error={run.error} title="Training run" />
        )
      ) : (
        run.data && (
          <KeyValue
            rows={[
              ["Run", <Link key="l" to={`/runs/${encodeURIComponent(run.data.run_id)}`}>{run.data.run_id}</Link>],
              ["Integrity", <Verified key="i" value={run.data.integrity_verified} />],
              [
                "Hash matches record",
                run.data.model_sha256 && trace.model_sha256
                  ? run.data.model_sha256 === trace.model_sha256
                    ? "yes"
                    : "no — different manifest"
                  : "—",
              ],
            ]}
          />
        )
      )}
    </div>
  );
}

function InputStep({ trace }: { trace: PredictionTrace }) {
  if (!trace.inputs) return <p className="muted">Inputs were not stored for this record (ML_STORE_INPUTS off).</p>;
  const stored = trace.inputs as StoredInput[];
  const names = Array.from(new Set(stored.flatMap((r) => [...Object.keys(r.numerical ?? {}), ...Object.keys(r.categorical ?? {})])));
  return (
    <div className="table-wrap">
      <table className="table compact">
        <thead>
          <tr>
            <th scope="col">Feature</th>
            {stored.map((_, i) => (
              <th key={i} scope="col" className="right">#{i}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {names.map((n) => (
            <tr key={n}>
              <th scope="row"><code>{n}</code></th>
              {stored.map((r, i) => (
                <td key={i} className="right">{fmtValue(r.numerical?.[n] ?? r.categorical?.[n])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">Stored after imputation; categories are stored as their index in the schema.</p>
    </div>
  );
}

function OodStep({ trace }: { trace: PredictionTrace }) {
  if (!trace.ood) return <p className="muted">This record has no OOD data (OOD off or older record).</p>;
  const ood = trace.ood;
  return (
    <div className="stack-sm">
      <p className="secondary small">
        {ood.method}, threshold {fmtNumber(ood.threshold)}, mode {ood.mode}
      </p>
      <ul className="list-plain">
        {ood.scores.map((score, i) => (
          <li key={i} className="cap-row">
            <span className="num">#{i} score {fmtNumber(score)}</span>
            {ood.flagged[i] ? <Badge tone="critical">Flagged</Badge> : <Badge>Not flagged</Badge>}
          </li>
        ))}
      </ul>
    </div>
  );
}

function ExplanationStep({ trace }: { trace: PredictionTrace }) {
  const { request } = useSettings();
  const schema = useModelSchema();
  const info = useModelInfo();
  const explain = useMutation({
    mutationFn: (records: InputRecord[]) =>
      request<ExplanationResponse>("/explain", { method: "POST", auth: "predict", body: { records: records.slice(0, 8) } }),
  });
  const records = trace.inputs && schema.data ? (trace.inputs as StoredInput[]).map((r) => decodeStoredInput(schema.data, r)) : null;
  let reason: string | null = null;
  if (IS_DEMO) reason = "The static demo has no model server.";
  else if (!trace.inputs) reason = "Inputs were not stored, so the explanation cannot be recomputed.";
  else if (info.data?.capabilities && !info.data.capabilities.explain_available) reason = "The server has no explanation background (ML_EXPLAIN_DIR).";
  else if (info.data && info.data.artifact_id !== trace.artifact_id) reason = `The server now serves ${info.data.artifact_id}, not ${trace.artifact_id}.`;
  else if (records && records.some((r) => r === null)) reason = "The stored inputs do not match the current input schema.";
  return (
    <div className="stack-sm">
      <p className="secondary small">Explanations are not stored with the record. They can be recomputed from stored inputs with the same model.</p>
      {reason ? (
        <Unavailable title="Recompute" reason={reason} />
      ) : (
        <div className="row">
          <button type="button" onClick={() => records && explain.mutate(records as InputRecord[])} disabled={!records || explain.isPending}>
            <Sigma className="icon" aria-hidden />
            {explain.isPending ? "Recomputing…" : "Recompute explanation"}
          </button>
        </div>
      )}
      {explain.isError && <ErrorMessage error={explain.error} title="Explanation failed" />}
      {explain.data && (
        <>
          <Badge tone="warning">Recomputed now · not the value at prediction time</Badge>
          <ContributionView result={explain.data} />
        </>
      )}
    </div>
  );
}

/** Side panel: the evidence behind one stored prediction, as a timeline. */
export function EvidencePanel({ requestId, onClose }: { requestId: string; onClose: () => void }) {
  const trace = usePredictionTrace(requestId);
  const heading = useRef<HTMLHeadingElement>(null);

  useEffect(() => {
    heading.current?.focus();
  }, [requestId]);

  return (
    <aside className="card side-panel" aria-labelledby="evidence-h">
      <div className="card-head">
        <div>
          <h2 id="evidence-h" ref={heading} tabIndex={-1}>
            Evidence chain
          </h2>
          <div className="hint">
            <code>{requestId}</code>
          </div>
        </div>
        <button type="button" className="icon-button ghost" onClick={onClose} aria-label="Close evidence panel">
          <X className="icon" aria-hidden />
        </button>
      </div>
      {IS_DEMO && (
        <div className="card-body pb-0">
          <Badge tone="warning">{SAMPLE_NOTICE}</Badge>
        </div>
      )}
      {trace.isPending && (
        <div className="card-body">
          <Loading />
        </div>
      )}
      {trace.isError && (
        <div className="card-body">
          <ErrorMessage error={trace.error} title="Could not load the record" />
        </div>
      )}
      {trace.data && (
        <ol className="timeline">
          <Step icon={<Gavel className="icon" />} title="1. Decision">
            <DecisionStep trace={trace.data} />
          </Step>
          <Step icon={<Box className="icon" />} title="2. Model">
            <ModelStep trace={trace.data} />
          </Step>
          <Step icon={<FileInput className="icon" />} title="3. Input">
            <InputStep trace={trace.data} />
          </Step>
          <Step icon={<Radar className="icon" />} title="4. Out-of-distribution check">
            <OodStep trace={trace.data} />
          </Step>
          <Step icon={<Sigma className="icon" />} title="5. Explanation" aside={<Badge>recomputed</Badge>}>
            <ExplanationStep trace={trace.data} />
          </Step>
          <Step icon={<Clock className="icon" />} title="6. Time and request">
            <KeyValue
              rows={[
                ["Recorded", fmtDate(trace.data.created_at_utc)],
                ["Request ID", <Sha key="r" value={trace.data.request_id} chars={36} />],
              ]}
            />
          </Step>
        </ol>
      )}
    </aside>
  );
}
