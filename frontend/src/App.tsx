import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { createBrowserRouter, createHashRouter, Link, Navigate, RouterProvider, type RouteObject } from "react-router-dom";
import { ApiError } from "./api/client";
import { SettingsProvider } from "./api/SettingsContext";
import type { Settings } from "./api/settings";
import { IS_DEMO } from "./config";
import { Empty } from "./components/Status";
import { Layout } from "./components/Layout";
import { ModelDetailPage, ModelsPage } from "./pages/ModelsPage";
import { MonitoringPage } from "./pages/MonitoringPage";
import { OverviewPage } from "./pages/OverviewPage";
import { PredictionsPage } from "./pages/PredictionsPage";
import { PredictPage } from "./pages/PredictPage";
import { RunDetailPage, RunsPage } from "./pages/RunsPage";
import { SettingsPage } from "./pages/SettingsPage";

export const routes: RouteObject[] = [
  {
    path: "/",
    element: <Layout />,
    children: [
      { index: true, element: <OverviewPage /> },
      { path: "predict", element: <PredictPage /> },
      // Old address of the separate explain screen.
      { path: "explain", element: <Navigate to="/predict?tab=explanation" replace /> },
      { path: "predictions", element: <PredictionsPage /> },
      { path: "models", element: <ModelsPage /> },
      { path: "models/:sha", element: <ModelDetailPage /> },
      { path: "runs", element: <RunsPage /> },
      { path: "runs/:runId", element: <RunDetailPage /> },
      { path: "monitoring", element: <MonitoringPage /> },
      { path: "settings", element: <SettingsPage /> },
      { path: "*", element: <Empty action={<Link to="/">Go to Overview</Link>}>Page not found.</Empty> },
    ],
  },
];

export function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        staleTime: 15_000,
        refetchOnWindowFocus: false,
        // Client errors (auth, not found, validation, rate limit) are not retried.
        retry: (count, error) => !(error instanceof ApiError && error.status >= 400 && error.status < 500) && count < 1,
      },
    },
  });
}

export function Providers({
  children,
  client,
  settings,
}: {
  children: React.ReactNode;
  client: QueryClient;
  settings?: Settings;
}) {
  return (
    <QueryClientProvider client={client}>
      <SettingsProvider initial={settings}>{children}</SettingsProvider>
    </QueryClientProvider>
  );
}

// GitHub Pages serves no SPA fallback, so the static demo uses hash URLs.
const router = IS_DEMO ? createHashRouter(routes) : createBrowserRouter(routes);
const queryClient = createQueryClient();

export default function App() {
  return (
    <Providers client={queryClient}>
      <RouterProvider router={router} />
    </Providers>
  );
}
