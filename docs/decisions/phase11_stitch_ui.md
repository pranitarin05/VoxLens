# Phase 11 addendum - Stitch screens wired to the API

The owner supplied Stitch-generated screens in
`ui frontend file/stitch_voxlens_customer_review_intelligence_dashboard/` and
asked for them to be used instead of the earlier hand-written SPA layouts.

## What is served

`scripts/prepare_stitch.py` copies the designs to `frontend/public/stitch/`:

| File | Page | Live API binding |
| --- | --- | --- |
| `home.html` | product home | static brand/design screen |
| `overview.html` | 01 Overview | `/health`, `/v1/stats/sentiment-trend`, `/v1/stats/top-aspects`, `/v1/model-comparison` |
| `aspects.html` | 02 Aspects | `/v1/stats/top-aspects` with category/sentiment/limit filters |
| `ask.html` | 03 Ask (RAG + SQL) | `POST /v1/ask` with live answer, route, citations and source cards |
| `models.html` | 04 Models | `/v1/model-comparison` with dataset selector |
| `drift.html` | 05 Drift | `/v1/drift/latest` status, share, counts and per-column scores |
| `demo.html` | 06 Live demo | `/v1/models`, `POST /v1/predict`, probability bars and aspect chips |
| `index.html` | redirect | old link now redirects to `overview.html` |
| `/` (Vite + nginx) | direct landing | 302 to `overview.html`; no intermediate link page |
| sidebar `Home` | all screens | keyboard ⌘/Ctrl+0, data-path `home` |

`bridge.js` is a single shared script that handles sidebar navigation (click and
⌘/Ctrl+1..6), the header health/model strip, and all API calls. The Tailwind
Play CDN script is vendored as `tailwind.js` so the screens render without an
external CDN connection.

## Verified locally

- API: `http://127.0.0.1:8000` — `/health` ok, database true.
- Vite: `http://127.0.0.1:5173` — all 8 screens returned HTTP 200 and `/api`
  proxy returned health, aspects, comparison and drift data.
- Bridge logic: jsdom run with mocked responses confirmed live replacement on
  Overview, Ask, Demo and Drift; a second run against the real local API
  confirmed real `/v1/ask` and `/v1/predict` responses populate the UI.
- `node --check frontend/public/stitch/bridge.js` passed.

## Limitations

- Decorative chart bars and marketing copy inside the Stitch screens remain
  design previews where the backend has no matching series; numeric KPI text,
  tables, answer and prediction panels are live.
- The nginx container image is still not built (Docker disk move, D6). The
  screens are served by the Vite dev server in the meantime.
