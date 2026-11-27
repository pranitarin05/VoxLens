# Phase 11 - React dashboard

Scope: PRD section 13 (dashboard), implemented as a React SPA instead of the
originally sketched Streamlit app (owner-approved decision, D25).

## Pages

1. **Overview** - KPIs and monthly sentiment trend from `/v1/stats/sentiment-trend`.
2. **Aspect explorer** - category/sentiment filters over `/v1/stats/top-aspects`.
3. **Ask** - question + optional category filter; shows answer, route, citations,
   abstention and numbered sources from `/v1/ask`.
4. **Model comparison** - measured rows from `/v1/model-comparison` (macro-F1 vs
   p95 scatter plus table with cost per 1k).
5. **Monitoring** - latest `drift_reports` row from `/v1/drift/latest` with the
   report path and status.
6. **Live demo** - score typed text with any loaded model via `/v1/predict`,
   showing probabilities, aspects and measured latency.

## Implementation

- Stack pinned in `frontend/package.json`: React 19.3.1, Vite 8.4.0, TypeScript
  7.0.2, Tailwind 4.3.5 (`@tailwindcss/vite`), Recharts 3.11.2, TanStack Query
  5.108.4, Vitest 5.1.2, jsdom 29.1.1. jsdom 31 requires Node >= 24.15; the
  local Node is 24.13.1, so 29.1.1 was selected after checking `npm view` engines.
- `/api` is proxied to `127.0.0.1:8000` in dev and to the `api` service by
  `frontend/nginx.conf` in the container. `VITE_API_BASE_URL` overrides it.
- Backend additions: CORS from `API_CORS_ORIGINS` (default `*`),
  `GET /v1/model-comparison` (CSV numbers typed as JSON numbers) and
  `GET /v1/drift/latest` (null when no report exists).
- `Dockerfile.frontend`: `node:24-alpine` build stage, `nginx:1.29-alpine`
  runtime; both tags were verified with `docker manifest inspect`.

## Measured facts

| Check | Command | Result |
| --- | --- | --- |
| Typecheck/lint | `npm run lint` (`tsc --noEmit`) | clean |
| Unit tests | `npm test` | 5 passed (2 files) |
| Production build | `npm run build` | dist 698.10 kB JS / 12.61 kB CSS; chunk-size warning only |
| Python contract tests | `pytest` | 102 passed |
| CI-replica Python tests | `pytest` in `.ci-venv` | 90 passed, 4 skipped |
| Live `/v1/model-comparison` | curl | 3 rows, path `results/model_comparison.csv` |
| Live `/v1/drift/latest` | curl | id 7, `drift_detected=true`, share 0.6 |
| Live CORS preflight | curl OPTIONS | 200, `access-control-allow-origin: *` |

## Limitations

- The nginx/image build is not run while the Docker disk is still on C: (D6).
  Local dev server, typecheck, tests and production build were verified.
- Vite reports one chunk > 500 kB (Recharts); no claim of an optimized bundle.
- The old `src/voc/dashboard/` Streamlit stub remains in the tree but is not
  the dashboard any more.
