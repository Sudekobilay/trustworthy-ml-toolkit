import { useQueries, useQuery } from "@tanstack/react-query";
import { useSettings } from "./SettingsContext";
import type { QueryValue } from "./client";
import type {
  DriftStatus,
  ModelInfo,
  ModelReport,
  ModelSchema,
  Page,
  PerformanceStatus,
  PredictionSummary,
  PredictionTrace,
  RegistryDetail,
  RegistryItem,
  RunDetail,
  RunSummary,
  TrustStatus,
} from "./types";
import { TRUST_STATUSES } from "./types";

// Query keys include the base URL and the key presence so changing Settings refetches.
function useScope() {
  const { settings, request } = useSettings();
  const scope = [settings.baseUrl, Boolean(settings.predictKey), Boolean(settings.traceReadKey)] as const;
  return { scope, request, settings };
}

export function useHealth() {
  const { scope, request } = useScope();
  return useQuery({
    queryKey: ["health", ...scope],
    queryFn: ({ signal }) => request<Record<string, string>>("/health/ready", { signal }),
  });
}

export function useModelInfo() {
  const { scope, request } = useScope();
  return useQuery({
    queryKey: ["model-info", ...scope],
    queryFn: ({ signal }) => request<ModelInfo>("/model/info", { signal }),
  });
}

export function useModelSchema() {
  const { scope, request } = useScope();
  return useQuery({
    queryKey: ["model-schema", ...scope],
    queryFn: ({ signal }) => request<ModelSchema>("/model/schema", { signal }),
  });
}

export function usePredictions(query: Record<string, QueryValue>) {
  const { scope, request } = useScope();
  return useQuery({
    queryKey: ["predictions", query, ...scope],
    queryFn: ({ signal }) =>
      request<Page<PredictionSummary>>("/predictions", { auth: "read", query, signal }),
    placeholderData: (previous) => previous,
  });
}

export function usePredictionTrace(requestId: string | null) {
  const { scope, request } = useScope();
  return useQuery({
    queryKey: ["trace", requestId, ...scope],
    enabled: Boolean(requestId),
    queryFn: ({ signal }) =>
      request<PredictionTrace>(`/predictions/${encodeURIComponent(requestId ?? "")}`, { auth: "read", signal }),
  });
}

export function useRegistryModels(query: Record<string, QueryValue>) {
  const { scope, request } = useScope();
  return useQuery({
    queryKey: ["registry-models", query, ...scope],
    queryFn: ({ signal }) => request<Page<RegistryItem>>("/registry/models", { auth: "read", query, signal }),
    placeholderData: (previous) => previous,
  });
}

export function useRegistryModel(sha: string | null | undefined) {
  const { scope, request } = useScope();
  return useQuery({
    queryKey: ["registry-model", sha, ...scope],
    enabled: Boolean(sha),
    queryFn: ({ signal }) =>
      request<RegistryDetail>(`/registry/models/${encodeURIComponent(sha ?? "")}`, { auth: "read", signal }),
  });
}

export function useRuns(query: Record<string, QueryValue>) {
  const { scope, request } = useScope();
  return useQuery({
    queryKey: ["runs", query, ...scope],
    queryFn: ({ signal }) => request<Page<RunSummary>>("/runs", { auth: "read", query, signal }),
    placeholderData: (previous) => previous,
  });
}

export function useRun(runId: string | null | undefined) {
  const { scope, request } = useScope();
  return useQuery({
    queryKey: ["run", runId, ...scope],
    enabled: Boolean(runId),
    queryFn: ({ signal }) => request<RunDetail>(`/runs/${encodeURIComponent(runId ?? "")}`, { auth: "read", signal }),
  });
}

export function useDrift(last: number) {
  const { scope, request } = useScope();
  return useQuery({
    queryKey: ["drift", last, ...scope],
    queryFn: ({ signal }) => request<DriftStatus>("/monitoring/drift", { auth: "read", query: { last }, signal }),
  });
}

export function usePerformance(last: number) {
  const { scope, request } = useScope();
  return useQuery({
    queryKey: ["performance", last, ...scope],
    queryFn: ({ signal }) =>
      request<PerformanceStatus>("/monitoring/performance", { auth: "read", query: { last }, signal }),
  });
}

export function useModelReport() {
  const { scope, request } = useScope();
  return useQuery({
    queryKey: ["model-report", ...scope],
    queryFn: ({ signal }) => request<ModelReport>("/model/report", { auth: "read", signal }),
  });
}

/** Totals per trust decision, from /predictions?decision=…&limit=1 (one request each). */
export function useDecisionCounts() {
  const { scope, request } = useScope();
  const results = useQueries({
    queries: TRUST_STATUSES.map((decision) => ({
      queryKey: ["decision-count", decision, ...scope],
      queryFn: ({ signal }: { signal: AbortSignal }) =>
        request<Page<PredictionSummary>>("/predictions", { auth: "read", query: { decision, limit: 1 }, signal }),
    })),
  });
  const error = results.find((r) => r.isError)?.error ?? null;
  const pending = results.some((r) => r.isPending);
  const counts = Object.fromEntries(
    TRUST_STATUSES.map((s, i) => [s, results[i].data?.total ?? 0]),
  ) as Record<TrustStatus, number>;
  return { counts, error, isPending: pending, isError: error !== null };
}
