import type { ReactNode } from "react";
import { Link } from "react-router-dom";
import { AlertCircle, Ban, Inbox, KeyRound } from "lucide-react";
import { ApiError, keyHeader, keyLabel } from "../api/client";

export function Loading({ label = "Loading…" }: { label?: string }) {
  return (
    <div className="skeleton" role="status" aria-live="polite">
      <span className="sr-only">{label}</span>
      <span aria-hidden />
      <span aria-hidden />
      <span aria-hidden />
    </div>
  );
}

export function Empty({ children, action }: { children: ReactNode; action?: ReactNode }) {
  return (
    <div className="state state-empty">
      <Inbox className="icon" aria-hidden />
      <p>{children}</p>
      {action}
    </div>
  );
}

/** Shown instead of an error when the browser has no key for an endpoint group. */
export function ConnectState({ error }: { error: ApiError }) {
  const auth = error.auth === "none" ? null : error.auth;
  return (
    <div className="state state-connect" role="note">
      <KeyRound className="icon" aria-hidden />
      <div className="state-body">
        <span className="state-title">Connect to see this</span>
        <span>
          Add the {keyLabel(error.auth)}
          {auth && (
            <>
              {" "}
              (<code>{keyHeader(auth)}</code>)
            </>
          )}{" "}
          in <Link to="/settings">Settings</Link>.
        </span>
      </div>
    </div>
  );
}

export function ErrorMessage({ error, title }: { error: unknown; title?: string }) {
  if (error instanceof ApiError && error.kind === "missing-key") return <ConnectState error={error} />;
  if (error instanceof ApiError && error.kind === "demo") return <Unavailable title={title ?? "This feature"} reason={error.message} />;
  const api = error instanceof ApiError ? error : null;
  const message = api ? api.message : error instanceof Error ? error.message : "Unexpected error.";
  return (
    <div className="state state-error" role="alert">
      <AlertCircle className="icon" aria-hidden />
      <div className="state-body">
        <span className="state-title">
          {title ?? "Request failed"}
          {api && api.status > 0 && <span className="muted"> · HTTP {api.status}</span>}
        </span>
        <span>{message}</span>
        {api?.detail && <span className="detail">Server says: {api.detail}</span>}
        {api?.requestId && (
          <span className="detail">
            Request ID: <code>{api.requestId}</code>
          </span>
        )}
      </div>
    </div>
  );
}

/** Explains that a feature is off, with the reason. Never pretends data exists. */
export function Unavailable({ title, reason }: { title: string; reason: ReactNode }) {
  return (
    <div className="state state-unavailable" role="note">
      <Ban className="icon" aria-hidden />
      <div className="state-body">
        <span className="state-title">{title} unavailable</span>
        <span>{reason}</span>
      </div>
    </div>
  );
}

/** For queries: loading, connect, unavailable or error; renders children with data. */
export function QueryView<T>({
  query,
  children,
  title,
  notFound,
}: {
  query: { isPending: boolean; isError: boolean; error: unknown; data: T | undefined };
  children: (data: T) => ReactNode;
  title?: string;
  notFound?: ReactNode;
}) {
  if (query.isError) {
    const error = query.error;
    if (notFound && error instanceof ApiError && error.status === 404 && error.kind === "http") {
      return <>{notFound}</>;
    }
    return <ErrorMessage error={error} title={title} />;
  }
  if (query.isPending || query.data === undefined) return <Loading />;
  return <>{children(query.data)}</>;
}
