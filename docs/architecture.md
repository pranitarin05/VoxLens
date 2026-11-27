# VoxLens architecture

Measured setup and results live in `README.md`, `results/` and `docs/decisions/`.
This document shows how the pieces connect.

## Batch and serving flow

```mermaid
flowchart LR
  A[Amazon Reviews 2023 JSONL] --> B[clean.py / Dask scale path]
  B --> C[data/processed/*.parquet]
  C --> D[db.load: products, reviews]
  C --> E[splits + model training]
  E --> F[MLflow registry: production alias]
  D --> G[models/score: predictions]
  G --> H[nlp.aspects: aspects]
  G --> I[rag.embed: pgvector + HNSW]
  D --> J[FastAPI /v1/stats]
  F --> K[FastAPI /v1/predict]
  H --> K
  I --> L[FastAPI /v1/ask: retrieve + grounded LLM]
  G --> M[FastAPI /v1/ask: whitelisted SQL for counts/trends]
  J --> N[React dashboard]
  K --> N
  L --> N
  M --> N
```

## Daily orchestration (Phase 10)

```mermaid
flowchart TD
  S[voc_daily @daily / manual] --> C1[check_new_data]
  C1 --> C2[clean: incoming prepare]
  C2 --> C3[load_postgres: ON CONFLICT DO NOTHING]
  C3 --> C4[score_new_reviews: production model]
  C4 --> C5[extract_aspects + load]
  C5 --> C6[embed_new_reviews: skip existing ids]
  C6 --> C7[drift_report: Evidently + drift_reports]
```

## Question answering router

```mermaid
flowchart TD
  Q[POST /v1/ask] --> R{analytical pattern?}
  R -->|yes| T[Whitelisted SQL template with parameters]
  T --> P[LLM phrases facts, no invented numbers]
  R -->|no| E[Embed question]
  E --> V[pgvector HNSW top-20 -> keep 8]
  V --> A[LLM answers from numbered snippets]
  A --> Z{evidence sufficient?}
  Z -->|yes| C[Answer + citations + sources]
  Z -->|no| X[Explicit abstention]
```

## Drift decision

```mermaid
flowchart TD
  R[Validation reference features] --> C[Evidently 0.7.23: 5 columns]
  N[Incoming reviews + predictions] --> C
  C --> M[drift_share >= threshold?]
  M -->|yes| D[drift_detected=true + HTML]
  M -->|no| OK[drift_detected=false + HTML]
```

## Boundaries

- The LLM never writes or executes SQL; it only phrases whitelisted facts and
  answers from numbered snippets with citations.
- Every filter value reaches SQL as a psycopg parameter; only category and
  aspect names are discovered from the database as whitelists.
- Model loading happens once at API startup; request latency excludes startup.
- Pipeline steps are idempotent: duplicate inserts are skipped by unique keys.
- Secrets stay in gitignored `.env`; `.env.example` holds variable names only.
