"""PRD 12: Evidently drift reports and the ``drift_reports`` audit row.

Evidently 0.7.23 still imports one legacy helper that pandas 3 removed; a small
compatibility shim restores it before the import (it is only used by legacy
data-integrity tests, not by the drift metrics used here).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import psycopg
import typer
import yaml

from voc.db.load import database_url

CONFIG_PATH = Path("configs/drift.yaml")
REFERENCE_PATH = Path("data/processed/drift_reference.parquet")
CURRENT_PATH = Path("data/processed/incoming_clean.parquet")
REPORT_DIR = Path("results/drift")

app = typer.Typer(add_completion=False, help="PRD 12: reference vs current drift report.")


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    """Thresholds and tracked columns (all configurable)."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def import_evidently() -> tuple[Any, Any]:
    """Import Evidently 0.7.23 with the pandas 3 compatibility shim."""
    import pandas.core.dtypes.common as common

    if not hasattr(common, "infer_dtype_from_object"):
        from pandas.api.types import infer_dtype

        common.infer_dtype_from_object = lambda value: infer_dtype([value])
    from evidently import Report
    from evidently.presets import DataDriftPreset

    return Report, DataDriftPreset


def feature_frame(reviews: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Join reviews to predictions and derive the five monitored features."""
    required = {"review_id", "clean_text"}
    if not required.issubset(reviews.columns):
        raise ValueError("reviews frame missing review_id/clean_text")
    prediction_columns = {"review_id", "label", "p_negative", "p_neutral", "p_positive"}
    if not prediction_columns.issubset(predictions.columns):
        raise ValueError("predictions frame missing label/probabilities")
    frame = reviews.loc[:, ["review_id", "clean_text"]].merge(
        predictions.loc[:, list(prediction_columns)], on="review_id", how="inner"
    )
    if frame.empty:
        raise ValueError("no reviews with matching predictions")
    text = frame["clean_text"].fillna("").astype(str)
    probabilities = frame[["p_negative", "p_neutral", "p_positive"]].astype(float)
    frame["text_length"] = text.str.len().astype(float)
    frame["word_count"] = text.str.split().map(len).astype(float)
    frame["non_ascii_share"] = text.map(
        lambda value: sum(ord(char) > 127 for char in value) / len(value) if value else 0.0
    )
    frame["confidence"] = probabilities.max(axis=1)
    frame["predicted_label"] = frame["label"].astype(str)
    return frame


def build_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Run Evidently and return (details, HTML string)."""
    config = config or load_config()
    columns = list(config["columns"])
    missing = [column for column in columns if column not in reference or column not in current]
    if missing:
        raise ValueError(f"drift features missing: {missing}")
    report_cls, preset_cls = import_evidently()
    numeric_threshold = float(config["column_drift_threshold"])
    preset = preset_cls(
        columns=columns,
        drift_share=float(config["drift_share_threshold"]),
        threshold=numeric_threshold,
        num_threshold=numeric_threshold,
        cat_threshold=numeric_threshold,
    )
    snapshot = report_cls([preset]).run(
        reference_data=reference.loc[:, columns], current_data=current.loc[:, columns]
    )
    raw = snapshot.dict()
    per_column: dict[str, dict[str, Any]] = {}
    reported_share = 0.0
    for metric in raw.get("metrics", []):
        metric_config = metric.get("config", {})
        metric_type = str(metric_config.get("type", ""))
        value = metric.get("value")
        if metric_type.endswith("DriftedColumnsCount") and isinstance(value, dict):
            reported_share = float(value.get("share", 0.0))
            continue
        column = metric_config.get("column")
        if column not in columns or value is None:
            continue
        score = float(value)
        method = str(metric_config.get("method", ""))
        is_p_value = "p_value" in method.lower()
        per_column[column] = {
            "score": round(score, 8),
            "method": method,
            "drifted": score < numeric_threshold if is_p_value else score > numeric_threshold,
        }
    share = sum(1 for value in per_column.values() if value["drifted"]) / len(columns)
    detected = reported_share >= float(config["drift_share_threshold"])
    details = {
        "drift_detected": detected,
        "drift_share": round(reported_share, 6),
        "computed_share": round(share, 6),
        "n_reference": len(reference),
        "n_current": len(current),
        "columns": per_column,
    }
    details["fingerprint"] = hashlib.sha256(
        json.dumps(details, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    return details, snapshot.get_html_str(False)


def save_report(
    details: dict[str, Any],
    html: str,
    *,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    report_dir: Path = REPORT_DIR,
) -> Path:
    """Write the HTML once and upsert one row per time window."""
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / f"drift_{details['fingerprint']}.html"
    if not path.exists():
        path.write_text(html, encoding="utf-8")
    conn = psycopg.connect(database_url())
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO drift_reports (
                  window_start, window_end, drift_detected, details, report_path
                ) VALUES (%s, %s, %s, %s::jsonb, %s)
                ON CONFLICT (window_start, window_end) DO NOTHING
                """,
                (
                    window_start.to_pydatetime(),
                    window_end.to_pydatetime(),
                    details["drift_detected"],
                    json.dumps(details, sort_keys=True),
                    path.as_posix(),
                ),
            )
        conn.commit()
    finally:
        conn.close()
    return path


def reference_from_val(
    val_frame: pd.DataFrame,
    predict_fn: Any,
    n: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Score a deterministic validation sample to build the reference frame."""
    sample = val_frame.sample(n=min(n, len(val_frame)), random_state=seed).reset_index(drop=True)
    rows = []
    for start in range(0, len(sample), 64):
        chunk = sample.iloc[start : start + 64]
        predictions = predict_fn(chunk["clean_text"].fillna("").astype(str).tolist())
        rows.extend(predictions)
    if len(rows) != len(sample):
        raise ValueError("predict_fn returned the wrong number of rows")
    prepared = pd.DataFrame(
        [
            {
                "review_id": review_id,
                "label": label,
                "p_negative": probs.get("negative", 0.0),
                "p_neutral": probs.get("neutral", 0.0),
                "p_positive": probs.get("positive", 0.0),
            }
            for review_id, (label, probs) in zip(sample["review_id"].tolist(), rows, strict=True)
        ]
    )
    return feature_frame(sample, prepared)


def current_from_db(review_ids: list[str], conn: psycopg.Connection) -> pd.DataFrame:
    """Build the current feature frame from reviews + production predictions."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT review_id, clean_text FROM reviews WHERE review_id = ANY(%s)",
            (review_ids,),
        )
        reviews = pd.DataFrame(cur.fetchall(), columns=["review_id", "clean_text"])
        cur.execute(
            "SELECT review_id, label, p_negative, p_neutral, p_positive "
            "FROM predictions WHERE model_name = 'distilbert' "
            "AND model_version = 'distilbert-60k-v1' AND review_id = ANY(%s)",
            (review_ids,),
        )
        predictions = pd.DataFrame(
            cur.fetchall(), columns=["review_id", "label", "p_negative", "p_neutral", "p_positive"]
        )
    return feature_frame(reviews, predictions)


@app.command("prepare-reference")
def prepare_reference_cmd(
    val_parquet: Annotated[Path, typer.Option()] = Path("data/processed/val_20k.parquet"),
    out: Annotated[Path, typer.Option()] = REFERENCE_PATH,
    n: Annotated[int, typer.Option(help="validation rows to score")] = 2000,
) -> None:
    """Score a validation sample with the production model as drift reference."""
    from voc.models.score import load_predict_fn

    frame = pd.read_parquet(val_parquet)
    features = reference_from_val(frame, load_predict_fn(), n=n)
    out.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(out, index=False)
    typer.echo(f"reference rows={len(features)} out={out}")


@app.command("run")
def run_cmd(
    current_parquet: Annotated[Path, typer.Option()] = CURRENT_PATH,
    reference_parquet: Annotated[Path, typer.Option()] = REFERENCE_PATH,
) -> None:
    """Compare the incoming batch against the reference and store the report."""
    reference = pd.read_parquet(reference_parquet)
    incoming = pd.read_parquet(current_parquet)
    conn = psycopg.connect(database_url())
    try:
        current = current_from_db(incoming["review_id"].astype(str).tolist(), conn)
    finally:
        conn.close()
    details, html = build_report(reference, current)
    window_start = pd.Timestamp(incoming["reviewed_at"].min())
    window_end = pd.Timestamp(incoming["reviewed_at"].max())
    if pd.isna(window_start) or pd.isna(window_end):
        window_start, window_end = pd.Timestamp.now(tz="UTC"), pd.Timestamp.now(tz="UTC")
    path = save_report(details, html, window_start=window_start, window_end=window_end)
    typer.echo(
        f"drift_detected={details['drift_detected']} share={details['drift_share']} report={path}"
    )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
