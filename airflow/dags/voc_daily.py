"""PRD 11: voc_daily - ingest -> clean -> load -> score -> aspects -> embed -> drift.

All tasks are idempotent: the incoming generator skips existing files, the DB
loader upserts on conflict, scoring/embeddings skip existing rows, and drift
reports are unique per time window. The DAG is run manually or daily.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

HOME = os.environ.get("VOX_HOME", "/opt/voxlens")
PYTHON = os.environ.get("VOX_PYTHON", "python")
PREFIX = f"cd {HOME} && {PYTHON} -m "

default_args = {
    "owner": "voc",
    "start_date": datetime(2026, 1, 1),
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}

with DAG(
    "voc_daily",
    default_args=default_args,
    schedule="@daily",
    catchup=False,
    tags=["voc", "batch"],
    doc_md=__doc__,
) as dag:
    check_new_data = BashOperator(
        task_id="check_new_data",
        bash_command=PREFIX + "voc.data.incoming check",
    )
    clean = BashOperator(
        task_id="clean",
        bash_command=PREFIX + "voc.data.incoming prepare",
    )
    load_postgres = BashOperator(
        task_id="load_postgres",
        bash_command=(
            PREFIX
            + "voc.db.load migrate && "
            + PREFIX
            + "voc.db.load load --parquet data/processed/incoming_clean.parquet"
        ),
    )
    score_new_reviews = BashOperator(
        task_id="score_new_reviews",
        bash_command=(PREFIX + "voc.models.score --parquet data/processed/incoming_clean.parquet"),
    )
    extract_aspects = BashOperator(
        task_id="extract_aspects",
        bash_command=(
            PREFIX + "voc.nlp.aspects extract --reviews data/processed/incoming_clean.parquet "
            "--out data/processed/incoming_aspects.parquet && "
            + PREFIX
            + "voc.nlp.aspects load --path data/processed/incoming_aspects.parquet"
        ),
    )
    embed_new_reviews = BashOperator(
        task_id="embed_new_reviews",
        bash_command=(
            PREFIX + "voc.rag.embed incoming --parquet data/processed/incoming_clean.parquet"
        ),
    )
    drift_report = BashOperator(
        task_id="drift_report",
        bash_command=(
            PREFIX
            + "voc.monitoring.drift run --current-parquet data/processed/incoming_clean.parquet"
        ),
    )

    (
        check_new_data
        >> clean
        >> load_postgres
        >> score_new_reviews
        >> extract_aspects
        >> embed_new_reviews
        >> drift_report
    )
