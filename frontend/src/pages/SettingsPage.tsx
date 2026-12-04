import { useState, type FormEvent } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, CheckCircle2, Save, Trash2, XCircle, Plug } from "lucide-react";
import { apiRequest, ApiError } from "../api/client";
import { useSettings } from "../api/SettingsContext";
import type { Settings } from "../api/settings";
import { IS_DEMO } from "../config";
import { Badge } from "../components/Badges";
import { Card, PageHeader } from "../components/Card";

interface Check {
  name: string;
  ok: boolean | null;
  message: string;
}

async function runChecks(settings: Settings): Promise<Check[]> {
  const probe = async (name: string, path: string, auth: "none" | "read", query?: Record<string, number>): Promise<Check> => {
    try {
      await apiRequest(settings, path, { auth, query });
      return { name, ok: true, message: "OK" };
    } catch (error) {
      if (error instanceof ApiError && error.kind === "missing-key") return { name, ok: null, message: "No key set" };
      return { name, ok: false, message: error instanceof ApiError ? error.message : "Failed" };
    }
  };
  return Promise.all([
    probe("API reachable (GET /health/ready)", "/health/ready", "none"),
    probe("Trace read key (GET /predictions)", "/predictions", "read", { limit: 1 }),
  ]);
}

export function SettingsPage() {
  const { settings, update, reset } = useSettings();
  const queryClient = useQueryClient();
  const [draft, setDraft] = useState<Settings>(settings);
  const [saved, setSaved] = useState(false);
  const [checks, setChecks] = useState<Check[] | null>(null);
  const [checking, setChecking] = useState(false);

  const submit = (event: FormEvent) => {
    event.preventDefault();
    update({ ...draft, baseUrl: draft.baseUrl.trim() || "/api" });
    void queryClient.invalidateQueries();
    setSaved(true);
  };

  const field = (name: keyof Settings, label: string, hint: string, type = "password") => (
    <div className="field">
      <label htmlFor={`set-${name}`}>{label}</label>
      <input
        id={`set-${name}`}
        type={type}
        autoComplete="off"
        spellCheck={false}
        value={draft[name]}
        disabled={IS_DEMO}
        onChange={(event) => {
          setSaved(false);
          setDraft({ ...draft, [name]: event.target.value });
        }}
      />
      <small>{hint}</small>
    </div>
  );

  return (
    <>
      <PageHeader title="Settings" description="Connection to the Trustworthy ML API. Nothing here is sent anywhere except as request headers to that API." />
      <div className="grid">
        <div className="span-7 stack">
          <Card title="Connection" id="conn">
            {IS_DEMO && (
              <div className="state state-unavailable mb-4" role="note">
                <AlertTriangle className="icon" aria-hidden />
                <span>The static demo reads bundled fixtures and does not use these settings.</span>
              </div>
            )}
            <form className="stack" onSubmit={submit} aria-label="Connection settings">
              {field("baseUrl", "API base URL", "\"/api\" uses the dev proxy to http://127.0.0.1:8000. A full URL needs ML_CORS_ORIGINS on the server.", "text")}
              {field("predictKey", "Predict key (X-Predict-Key)", "For /predict, /what-if and /explain (ML_PREDICT_KEY).")}
              {field("traceReadKey", "Trace read key (X-Trace-Read-Key)", "For history, models, runs, report and monitoring (ML_TRACE_READ_KEY).")}
              {field("feedbackKey", "Feedback key (X-Feedback-Key)", "For POST /feedback (ML_FEEDBACK_KEY).")}
              <div className="actions">
                <button type="submit" className="primary" disabled={IS_DEMO}>
                  <Save className="icon" aria-hidden />
                  Save
                </button>
                <button
                  type="button"
                  disabled={IS_DEMO || checking}
                  onClick={async () => {
                    setChecking(true);
                    setChecks(await runChecks({ ...draft, baseUrl: draft.baseUrl.trim() || "/api" }));
                    setChecking(false);
                  }}
                >
                  <Plug className="icon" aria-hidden />
                  {checking ? "Testing…" : "Test connection"}
                </button>
                <button
                  type="button"
                  className="danger"
                  disabled={IS_DEMO}
                  onClick={() => {
                    reset();
                    setDraft({ baseUrl: "/api", predictKey: "", traceReadKey: "", feedbackKey: "" });
                    setChecks(null);
                    void queryClient.invalidateQueries();
                  }}
                >
                  <Trash2 className="icon" aria-hidden />
                  Clear all
                </button>
                {saved && <span className="small muted" role="status">Saved for this tab.</span>}
              </div>
            </form>
          </Card>
          {checks && (
            <Card title="Connection test" id="checks">
              <ul className="list-plain">
                {checks.map((c) => (
                  <li key={c.name} className="cap-row">
                    <span>{c.name}</span>
                    {c.ok === true ? (
                      <Badge tone="success" icon={<CheckCircle2 className="icon" aria-hidden />}>OK</Badge>
                    ) : c.ok === null ? (
                      <Badge>{c.message}</Badge>
                    ) : (
                      <span className="stack-sm align-end">
                        <Badge tone="critical" icon={<XCircle className="icon" aria-hidden />}>Failed</Badge>
                        <span className="reason">{c.message}</span>
                      </span>
                    )}
                  </li>
                ))}
              </ul>
              <p className="note mt-2">
                The predict and feedback keys are not tested here: their endpoints only accept writes.
              </p>
            </Card>
          )}
        </div>
        <div className="span-5">
          <Card title="Where keys are kept" id="keys-note">
            <div className="stack-sm secondary">
              <p>
                Keys are stored in this browser tab&apos;s <code>sessionStorage</code> and cleared when the tab closes.
                They are sent only as request headers to the API above.
              </p>
              <p>
                This is for local and demo use. A key in a browser is not secret; do not enter production keys on shared
                machines. Production access needs a server-side session (not part of this console).
              </p>
            </div>
          </Card>
        </div>
      </div>
    </>
  );
}
