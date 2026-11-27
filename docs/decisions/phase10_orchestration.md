# Phase 10 - Airflow DAG and drift monitoring

Scope: PRD sections 11 and 12 (orchestration and monitoring).

## Implementation

- `scripts/make_incoming.py` equivalent: `python -m voc.data.incoming generate`.
  It samples validation reviews, assigns fresh deterministic review ids and
  writes two parquet batches to `data/incoming/` (normal, deliberately drifted).
  Files are never overwritten, so re-running is idempotent. `check` and
  `prepare` commands feed the DAG.
- `python -m voc.db.load migrate --parquet ...` applies migrations 0003 (unique
  `(window_start, window_end)` on `drift_reports`) and 0004 (`incoming` added to
  the `split` check constraint). The loader uses `ON CONFLICT DO NOTHING`.
- `python -m voc.models.score --parquet ...` scores with the saved production
  DistilBERT and inserts `predictions` with `ON CONFLICT DO NOTHING` on
  `(review_id, model_name, model_version)`.
- Aspect extraction/load and `python -m voc.rag.embed incoming` handle the new
  rows only; both are idempotent.
- `python -m voc.monitoring.drift run` uses Evidently 0.7.23 to compare the
  validation reference against the incoming batch on text length, word count,
  non-ASCII share, predicted label and confidence. It writes an HTML report to
  `results/drift/`, one row per time window in `drift_reports`, and prints
  `drift_detected` plus the drifted-column share.
- `airflow/dags/voc_daily.py` chains the seven PRD tasks with `retries=2`,
  a daily schedule and manual trigger; every command maps to an idempotent CLI.
- Airflow 2.11.2 (latest 2.x line, Python 3.11 compatible) is pinned in the
  dedicated image. The services are behind the `airflow` Compose profile so
  `make up` keeps working before the image is built.

## Measured facts

| Item | Command | Result |
| --- | --- | --- |
| Batch generation | `python -m voc.data.incoming generate --n 300` | 300 normal + 300 drifted rows |
| DB load | `python -m voc.db.load load --parquet data/processed/incoming_clean.parquet` | 600 inserted; rerun 0 |
| Extra drifted batch | new id `batch_drifted_v2.parquet` | +300 rows; total incoming 900 |
| Production scoring | `python -m voc.models.score --parquet data/processed/incoming_clean.parquet` | 900 predictions attempted |
| Aspect extraction | `python -m voc.nlp.aspects extract ... --limit 900` | 4,082 aspects / 559 reviews; load rerun 0 |
| Incremental embeddings | `python -m voc.rag.embed incoming --parquet ...` | 900 inserted; rerun `to_embed=0` |
| Drift reference | `python -m voc.monitoring.drift prepare-reference --n 2000` | 2,000 validation rows scored |
| Normal batch drift | `python -m voc.monitoring.drift run --current-parquet data/incoming/batch_normal.parquet` | `drift_detected=False`, share 0.0 |
| Drifted batch drift | same with `batch_drifted_v2.parquet` | `drift_detected=True`, share 0.6 |

`configs/drift.yaml` contains the configurable column threshold (0.5) and
dataset drift share (0.5). With Evidently's normed Wasserstein/Jensen-Shannon
scores the normal batch scores at most 0.134 per column; the drifted batch
scores 8.9 (text length), 7.0 (word count) and 30.0 (non-ASCII share), so 3 of
5 columns drift.

## Limitations

- Evidently 0.7.23 still imports one pandas helper removed in pandas 3;
  `import_evidently()` installs a local compatibility shim before importing.
  The shim is isolated to this module and documented in its docstring.
- The Airflow container image is **not built**: the Docker disk image is still
  on C: (D6, waiting on the user). The DAG was verified by AST structure tests
  and every task command was executed locally; no Airflow UI run is claimed.
- The drift reference is a deterministic 2,000-row validation sample (not all
  20k rows) to keep the local CPU run short; the size is configurable.
