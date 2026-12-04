import type { Settings } from "./settings";

/** Which key a request needs; header names follow docs/api.md. */
export type AuthKind = "none" | "predict" | "read" | "feedback";

const HEADERS: Record<Exclude<AuthKind, "none">, { header: string; field: keyof Settings; label: string }> = {
  predict: { header: "X-Predict-Key", field: "predictKey", label: "predict key" },
  read: { header: "X-Trace-Read-Key", field: "traceReadKey", label: "trace read key" },
  feedback: { header: "X-Feedback-Key", field: "feedbackKey", label: "feedback key" },
};

/**
 * "missing-key": the browser has no key for this endpoint group, so nothing was sent.
 * "demo": the static demo build has no data for this endpoint.
 */
export type ApiErrorKind = "http" | "missing-key" | "demo";

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string | null;
  readonly requestId: string | null;
  readonly kind: ApiErrorKind;
  readonly auth: AuthKind;

  constructor(
    status: number,
    message: string,
    detail: string | null,
    requestId: string | null,
    kind: ApiErrorKind = "http",
    auth: AuthKind = "none",
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.requestId = requestId;
    this.kind = kind;
    this.auth = auth;
  }
}

/** Human label of the key an endpoint group needs, e.g. "trace read key". */
export function keyLabel(auth: AuthKind): string {
  return auth === "none" ? "API key" : HEADERS[auth].label;
}

/** Header name of the key an endpoint group needs. */
export function keyHeader(auth: Exclude<AuthKind, "none">): string {
  return HEADERS[auth].header;
}

/** Readable message for an HTTP status, independent of the backend's wording. */
export function describeStatus(status: number, auth: AuthKind): string {
  const keyLabel = auth === "none" ? "API key" : HEADERS[auth].label;
  switch (status) {
    case 0:
      return "The API could not be reached. Check the base URL in Settings and that the backend is running.";
    case 401:
      return `Not authorised: the ${keyLabel} is missing or wrong. Set it in Settings.`;
    case 403:
      return `Forbidden: the ${keyLabel} is not accepted for this endpoint.`;
    case 404:
      return "Not found, or this feature is not configured on the server.";
    case 409:
      return "Conflict: this record already has a value that cannot be changed.";
    case 413:
      return "The request body is too large.";
    case 422:
      return "The request was rejected by validation.";
    case 429:
      return "Rate limit reached. Wait a moment and try again.";
    case 503:
      return "The service or this feature is unavailable (not configured, key not set on the server, or not ready).";
    default:
      return status >= 500 ? `Server error (${status}).` : `Request failed (${status}).`;
  }
}

function formatDetail(detail: unknown): string | null {
  if (detail == null) return null;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        if (item && typeof item === "object" && "msg" in item) {
          const loc = Array.isArray((item as { loc?: unknown }).loc)
            ? ((item as { loc: unknown[] }).loc).filter((part) => part !== "body").join(".")
            : "";
          return loc ? `${loc}: ${String((item as { msg: unknown }).msg)}` : String((item as { msg: unknown }).msg);
        }
        return JSON.stringify(item);
      })
      .join("; ");
  }
  return JSON.stringify(detail);
}

export type QueryValue = string | number | boolean | null | undefined;

export interface RequestOptions {
  auth?: AuthKind;
  method?: "GET" | "POST";
  body?: unknown;
  query?: Record<string, QueryValue>;
  signal?: AbortSignal;
}

export function buildUrl(baseUrl: string, path: string, query?: Record<string, QueryValue>): string {
  const base = baseUrl.replace(/\/+$/, "");
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query ?? {})) {
    if (value === undefined || value === null || value === "") continue;
    params.set(key, String(value));
  }
  const qs = params.toString();
  return `${base}${path}${qs ? `?${qs}` : ""}`;
}

export async function apiRequest<T>(settings: Settings, path: string, options: RequestOptions = {}): Promise<T> {
  const auth = options.auth ?? "none";
  const headers: Record<string, string> = { Accept: "application/json" };
  if (auth !== "none") {
    const spec = HEADERS[auth];
    const key = settings[spec.field];
    if (!key) {
      throw new ApiError(401, `No ${spec.label} set. Open Settings to add it.`, null, null, "missing-key", auth);
    }
    headers[spec.header] = key;
  }
  if (options.body !== undefined) headers["Content-Type"] = "application/json";

  let response: Response;
  try {
    response = await fetch(buildUrl(settings.baseUrl, path, options.query), {
      method: options.method ?? "GET",
      headers,
      body: options.body === undefined ? undefined : JSON.stringify(options.body),
      signal: options.signal,
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new ApiError(0, describeStatus(0, auth), null, null, "http", auth);
  }

  const requestId = response.headers.get("X-Request-ID");
  const text = await response.text();
  let payload: unknown = null;
  if (text) {
    try {
      payload = JSON.parse(text);
    } catch {
      payload = text;
    }
  }
  if (!response.ok) {
    const detail =
      payload && typeof payload === "object" && "detail" in payload
        ? formatDetail((payload as { detail: unknown }).detail)
        : typeof payload === "string"
          ? payload.slice(0, 300)
          : null;
    throw new ApiError(response.status, describeStatus(response.status, auth), detail, requestId, "http", auth);
  }
  return payload as T;
}
