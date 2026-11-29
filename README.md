# VoxLens — Voice-of-Customer Intelligence Platform

Local MLOps demo: Amazon Reviews 2023 → cleaning → PostgreSQL/pgvector → four sentiment models compared → aspect extraction → FastAPI → RAG Q&A → Airflow + drift → Streamlit.

Spec: [`docs/PRD.md`](docs/PRD.md). Flow: [`flow.md`](flow.md). Decisions: [`decision.md`](decision.md).

## Status (measured, not aspirational)

| Phase | State | Evidence |
|---|---|---|
| 0 Scaffolding + CI | done | `make lint` / `make test` green; GitHub Actions green |
| 1 Data (ingest/clean/splits/EDA) | done | 3,202,467 raw → 3,024,584 cleaned; 80/10/10; four eval files; `notebooks/eda.ipynb` executed |
| 2 Scale (Dask + parity + bench) | done | 10k exact parity (9,727 rows); 12 benchmark points in `results/benchmarks/processing.csv` |
| 3 DB (Postgres + COPY + 8 queries) | done | 914,983 products + 3,024,584 reviews in Postgres (= parquet); 8 analytics SQL files executed |
| 4 Evaluation + TF-IDF baseline | done | TF-IDF (C=1.0) val macro-F1 0.6997; `results/model_comparison.csv/.md` from `llm_test_1500` + `test_50k`; runs logged to MLflow |
| 5 Transformers (DistilBERT/BERT) | done | DistilBERT (60k, 1 epoch): `llm_test_1500` macro-F1 0.7095, `test_50k` 0.7090, p95 8.26/8.47 ms; BERT-base (30k, 1 epoch): 0.6851/0.6987, p95 15.12/16.50 ms. Both trained to completion in 250-step GPU chunks (peak 64 °C). DistilBERT registered in MLflow with alias `production`. |
| 6 LLM zero-shot | done | `openai/gpt-oss-120b` on a deterministic 900-row subset (`llm_test_900`): acc 0.8322, macro-F1 0.6463, parse-failure 1.11%, p95 1424 ms; total spend $0.0436 (cap $5). Free tier allows 1000 requests/day/model; details in `decision.md` D19. |
| 7 Aspects | code + DB done; gold draft awaiting owner review | 16-aspect taxonomy; spaCy `en_core_web_sm` 3.8.0 + PhraseMatcher; DistilBERT per aspect sentence. 5,000 reviews → 7,111 aspect rows (3,125 reviews) loaded idempotently into Postgres. Draft 100-sentence gold: P 0.8929 / R 1.0 / F1 0.9434, sentiment 1.0 — **circular until you correct the labels**. |
| 8 API | done (container build pending Docker disk move) | FastAPI: `/health`, `/v1/models`, `/v1/predict`, `/v1/predict/batch`, `/v1/stats/sentiment-trend`, `/v1/stats/top-aspects`, `/v1/ask`. Models load once at startup; request-id + JSON logs; parameterised SQL; every predict written to `api_requests`. Measured load test: p50 223 / p95 240 / p99 249 ms, 0/200 errors (`results/api_load_test.md`). |
| 9 RAG | done (owner review pending) | 200k stratified MiniLM embeddings in pgvector + HNSW; top-20 to keep-8 retrieval; whitelisted SQL router for analytical questions; strict grounded JSON with citations + abstention; `/v1/ask`. Gold: 20 analytical (100% numeric match to independent SQL), 30 qualitative (hit@8 96.7%, faithfulness 93.1%), 10 unanswerable (80% abstained). Owner must review `eval/rag_gold.jsonl` and spot-check 20 answers. `results/rag_eval.md`. |
| 10 Airflow + drift | done locally (image build pending Docker disk move) | `voc_daily` DAG: check -> clean -> load -> score -> aspects -> embed -> drift, retries=2. Deterministic normal/drifted incoming batches; Evidently 0.7.23 report on five features + `drift_reports` row. Measured: normal `drift_detected=False` (share 0.0), drifted batch `True` (share 0.6); all DAG task commands ran locally and re-runs inserted 0 rows. Airflow 2.11.2 image is profile-gated. `docs/decisions/phase10_orchestration.md`. |
| 11 Dashboard | done locally (image build pending Docker disk move) | React 19 + TypeScript + Vite SPA with six pages: overview, aspect explorer, Ask (sources/abstentions), model comparison, monitoring, live demo. Backend gained CORS, `/v1/model-comparison` and `/v1/drift/latest`. Pinned deps, 5 Vitest tests, clean typecheck and production build; CI has a Node job. `docs/decisions/phase11_frontend.md`. |
| 12 Packaging | done | `docs/architecture.md` Mermaid diagrams, read-only `make smoke` (1,000 rows in **17.47 s**, `results/smoke.json`), CI green on Python + Node, acceptance checklist below. Remaining items need owner action (gold reviews, Docker disk move, container UI run, demo video). |

Row counts come from `make ingest` / `clean` / `splits` / `db-load` runs (2026-10-27/29). Benchmarks are in the CSV (measured, not estimated).

## Quickstart

```bash
# Python 3.11, GNU make, Docker Desktop
make setup          # venv + pinned deps + .env from example
make lint && make test
make up             # Postgres (pgvector) only until Phase 4+
make ingest         # download raw jsonl.gz (skips existing)
make clean          # pandas reference cleaner → data/processed/
make splits         # hash split + train_200k / val_20k / test_50k / llm_test_1500
make eda            # execute notebooks/eda.ipynb
```

Secrets live only in gitignored `.env` (see `.env.example` for names). Never commit `.env` or data files.

## Dataset

Amazon Reviews 2023 (McAuley Lab). Categories: **Amazon_Fashion** + **All_Beauty** (~3.2M reviews). The dataset card declares no licence field; used for research/portfolio with attribution to McAuley Lab — see `decision.md` D10.

## Layout

```
src/voc/     data, db, models, evaluation, nlp, api, rag, monitoring, dashboard
configs/     labels, pricing, aspects, training (seed 42)
sql/         migrations + analytics queries
tests/       pytest (unit; no GPU/LLM required)
results/     benchmarks, model comparison, drift reports
notebooks/   eda.ipynb
```

## Commands

| Command | Does |
|---|---|
| `make setup` | create `.venv`, install `.[dev]` |
| `make setup-ml` | also install torch/transformers/mlflow/spacy/groq |
| `make lint` / `make test` | ruff + pytest |
| `make up` / `make down` / `make logs` | Docker Compose services |
| `make ingest` `clean` `splits` `eda` | Phase 1 pipeline |
| `make dask` `parity` `bench` | Phase 2 Dask cleaner / FR-3 parity / one bench point |
| `make db-migrate` `db-load` `db-counts` `db-analytics` | Phase 3 Postgres |
| `make eval-tfidf` `compare` `mlflow-ui` | Phase 4 TF-IDF baseline + comparison files + MLflow UI |
| `make smoke-transformer` `train-chunk` `train-distilbert` `eval-distilbert` `train-bert` | Phase 5 transformer training (GPU) |
| `make aspects-extract` `aspects-load` `aspects-gold` `aspects-eval` | Phase 7 aspect extraction, DB load, gold draft, scoring |
| `make api-run` `api-test` `api-load` | Phase 8 API server, contract tests, measured latency |
| `make rag-embed` `rag-gold` `rag-eval` `rag-test` | Phase 9 embeddings + HNSW, gold set, evaluation, tests |
| `make incoming-generate` `drift-reference` `drift-run` `phase10-test` | Phase 10 incoming batches, drift reference/run, tests |
| `make airflow-up` `airflow-db` | Phase 10 Airflow containers (after the Docker disk move) |
| `make frontend-install` `frontend-test` `frontend-build` `frontend-run` `dashboard-up` | Phase 11 SPA install, tests, build, dev server, nginx container |

Phase 7 also needs the spaCy model (not on PyPI as a normal dep):

```bash
python -m pip install "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
```

## Local live UI (Stitch screens)

The owner-supplied Stitch screens are served from `frontend/public/stitch/` and
wired to the API by `bridge.js`. Start the API (`make api-run`) and then
`make stitch-serve`:

- Direct dashboard: `http://127.0.0.1:5173/` (redirects to Overview; the old `/stitch/index.html` also redirects)
- 01 Overview: `http://127.0.0.1:5173/stitch/overview.html`
- 02 Aspects: `http://127.0.0.1:5173/stitch/aspects.html`
- 03 Ask: `http://127.0.0.1:5173/stitch/ask.html`
- 04 Models: `http://127.0.0.1:5173/stitch/models.html`
- 05 Drift: `http://127.0.0.1:5173/stitch/drift.html`
- 06 Live demo: `http://127.0.0.1:5173/stitch/demo.html`

Run `make stitch-prepare` to regenerate the screens from `ui frontend file/`.
See `docs/decisions/phase11_stitch_ui.md`.

## Acceptance checklist

- [x] Phases 0-11 code, tests and documented decisions (`decision.md`, `docs/decisions/`).
- [x] Python CI job green on the final Phase 11 commit; Node CI job green.
- [x] Read-only `make smoke` produces `results/smoke.json` in under 5 minutes.
- [ ] Owner reviews/corrects `eval/aspect_gold.jsonl` (100 sentences) and reruns `make aspects-eval`.
- [ ] Owner reviews `eval/rag_gold.jsonl` (30 draft key points, 10 unanswerable) and manually checks 20 RAG answers as required by PRD section 10.
- [ ] Move the Docker disk image from `C:\Users\asus\AppData\Local\Docker\wsl\disk\` to `D:\Docker` in Docker Desktop -> Settings -> Resources -> Advanced (D6), then rebuild the API/Airflow/frontend images.
- [ ] After the disk move: `make airflow-db`, `make airflow-up`, `make dashboard-up`, trigger `voc_daily` manually and confirm one UI run.
- [ ] Record a 2-3 minute demo video walking the six dashboard pages and a drifted batch.

## Licence

Code: MIT (see `pyproject.toml`). Dataset: no explicit licence on the card (D10).
