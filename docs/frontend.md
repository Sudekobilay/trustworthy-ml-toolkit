# Web console

`frontend/` is a single-page console for the API, built with React, TypeScript and
Vite. It only calls the documented HTTP endpoints (see [API](api.md)) and shows what
they return; features the server has not configured are shown as unavailable with
the reason, never with placeholder data.

| Screen | Endpoints |
| --- | --- |
| Overview | `/health/ready`, `/model/info` (capabilities), `/model/report` (test metrics), `/predictions` (decision totals, last 10) |
| Predict (Result, What-if, Explanation tabs) | `/model/schema`, `/predict`, `/what-if`, `/explain` |
| Prediction history + evidence chain | `/predictions`, `/predictions/{id}` → `/registry/models/{sha}`, `/runs/{run_id}`; explanation recomputed with `/explain` from stored inputs |
| Models & evaluation (Evaluation, Fairness, Registry tabs) | `/model/report`, `/registry/models[/{sha}]` |
| Training runs + lineage | `/runs[/{run_id}]` |
| Monitoring | `/monitoring/drift`, `/monitoring/performance`, `POST /feedback` |
| Settings | none (browser only); connection test uses `/health/ready` and `/predictions` |

Explanations are not stored with a prediction trace. The evidence chain can
recompute one from the stored inputs (only with `ML_STORE_INPUTS` on, the same
artifact still served and `/explain` available) and labels the result as
recomputed, not as the value at prediction time.

Visual values (colours, type scale, spacing, radius, densities) live in one file,
`src/styles/tokens.css`; components use only those variables. Icons are Lucide;
fonts (Inter, JetBrains Mono) are bundled with `@fontsource`, so no font CDN is called.

## Requirements

Node.js 20.19+ or 22.12+ (developed with Node 22) and npm.

## Running locally

Start the API as described in [API](api.md#running-the-api) with `ML_PREDICT_KEY`
and `ML_TRACE_READ_KEY` set, then in another terminal (PowerShell or bash):

```
cd frontend
npm ci
npm run dev
```

Open http://localhost:5173, click **Settings** and enter the keys. Keys and the API
base URL are kept in `sessionStorage` for the current tab only and sent as
`X-Predict-Key`, `X-Trace-Read-Key` and `X-Feedback-Key` headers. The console is meant
for local and demo use; do not enter production keys on shared machines.

### Reaching the API

- **Dev proxy (default).** The base URL `/api` is proxied by Vite to
  `http://127.0.0.1:8000`; no CORS setup is needed. Set `VITE_BACKEND_URL` before
  `npm run dev` to proxy elsewhere.
- **CORS.** To call the API directly (for example from `npm run preview` or a static
  host), set the base URL in Settings to the API origin and start the API with
  `ML_CORS_ORIGINS=http://localhost:5173` (comma-separated exact origins).

## Static demo (GitHub Pages)

`npm run build:demo` (or `npm run dev:demo`) builds the console with `--mode demo`.
It makes no API calls: data comes from `src/demo/fixtures.ts`, which contains only

- the measured UCI Adult evaluation results from
  [training and evaluation](training-and-evaluation.md#adult-results)
  (run `tabular_4dlyd8bm`; validation and test metrics, DP and EO gaps by `sex`, abstention),
- the input schema from `examples/adult_schema.json`,
- a few prediction records clearly labelled as sample data (not model output).

Values that were not published (model SHA-256, per-group selection rates, slices,
training history) are left empty. Predict, what-if, explanations, registry and
monitoring are shown as unavailable in the demo. The demo uses hash URLs
(`#/predictions`) because GitHub Pages has no SPA fallback. The `Pages demo`
workflow (`.github/workflows/pages.yml`) publishes it after Pages is set to
"GitHub Actions" in the repository settings.

## Scripts

| Command | Purpose |
| --- | --- |
| `npm run dev` | Development server with the API proxy |
| `npm run build` | Type-check and build to `frontend/dist` |
| `npm run dev:demo` / `npm run build:demo` | Static demo with fixture data (see above) |
| `npm run typecheck` | TypeScript check |
| `npm run lint` | ESLint |
| `npm test` | Vitest + Testing Library (fetch is mocked) |
| `npm run openapi` | Dump `openapi.json` from the backend and regenerate `src/api/schema.d.ts` |

`npm run openapi` runs Python from the repository root; it uses `$PYTHON` (or
`$env:PYTHON` in PowerShell) if set, otherwise `python`, which must have the package
installed. The generated files are committed, so the frontend builds without Python.
Endpoints that the backend declares as free-form objects (runs, registry,
monitoring, schema, prediction lists) are typed by hand in `src/api/types.ts`.

## Limitations

- No datasets or data-quality screens: the API has no endpoints for them yet.
- Registry is read-only; promotion is done with the promotion-gate CLI.
- Fairness is measured only; mitigation is not applied by the API.
- Drift and performance are computed when the page requests them; there is no
  scheduled job or alerting.
- Calibration details are reported by the API only for the serving run.
- Keys are kept in `sessionStorage`; production use needs a server-side session.
- The bundle includes ECharts (~345 kB gzipped in total).
