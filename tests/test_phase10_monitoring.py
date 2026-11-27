"""Phase 10: incoming batches, production scoring, drift and DAG structure."""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd
import pytest

from voc.data.incoming import build_batch, prepare
from voc.models.score import score_frame
from voc.monitoring.drift import build_report, feature_frame

PROBS = {"negative": 0.1, "neutral": 0.2, "positive": 0.7}


def sample_reviews() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "review_id": f"r{index}",
                "product_id": "P1",
                "category": "All_Beauty",
                "rating": 5,
                "label": "positive",
                "title": "Title",
                "text": "a good product that works",
                "clean_text": "a good product that works",
                "reviewed_at": pd.Timestamp("2024-01-01", tz="UTC"),
                "split": "val",
            }
            for index in range(10)
        ]
    )


def fake_predict(texts: list[str]) -> list[tuple[str, dict[str, float]]]:
    return [("positive", dict(PROBS)) for _ in texts]


class FakeCursor:
    def __init__(self, conn: FakeConn) -> None:
        self.conn = conn

    def executemany(self, sql: str, rows: list[tuple]) -> None:
        self.conn.sql = sql
        self.conn.rows.extend(rows)

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *args: object) -> bool:
        return False


class FakeConn:
    def __init__(self) -> None:
        self.rows: list[tuple] = []
        self.sql = ""

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def commit(self) -> None:
        return None


def test_build_batch_is_deterministic_and_drift_changes_text(tmp_path: Path) -> None:
    source = sample_reviews()
    normal = build_batch(source, n=5, seed=42, drifted=False, batch_id="batch_normal.parquet")
    repeat = build_batch(source, n=5, seed=42, drifted=False, batch_id="batch_normal.parquet")
    drifted = build_batch(
        source, n=5, seed=42, drifted=True, batch_id="batch_drifted.parquet", day_offset=1
    )
    assert normal.equals(repeat)
    assert len(normal) == 5
    assert normal["split"].unique().tolist() == ["incoming"]
    assert not normal["review_id"].isin(source["review_id"]).any()
    assert drifted["text"].str.len().mean() > normal["text"].str.len().mean()
    assert drifted["reviewed_at"].min() > normal["reviewed_at"].max()
    normal.to_parquet(tmp_path / "batch_normal.parquet", index=False)
    drifted.to_parquet(tmp_path / "batch_drifted.parquet", index=False)
    prepared = prepare(in_dir=tmp_path, out=tmp_path / "prepared.parquet")
    assert len(prepared) == 10


def test_score_frame_uses_parameterised_upsert(tmp_path: Path) -> None:
    frame = sample_reviews()
    conn = FakeConn()
    inserted = score_frame(frame, fake_predict, conn=conn)  # type: ignore[arg-type]
    assert inserted == 10
    assert len(conn.rows) == 10
    assert "ON CONFLICT (review_id, model_name, model_version) DO NOTHING" in conn.sql
    assert all(row[3] == "positive" for row in conn.rows)
    assert all("%s" in conn.sql for _ in range(1))


def test_feature_frame_derives_five_monitored_columns() -> None:
    reviews = sample_reviews()
    predictions = pd.DataFrame(
        [
            {
                "review_id": f"r{index}",
                "label": "positive" if index % 2 else "negative",
                "p_negative": 0.7 if index % 2 == 0 else 0.1,
                "p_neutral": 0.2,
                "p_positive": 0.1 if index % 2 == 0 else 0.7,
            }
            for index in range(10)
        ]
    )
    features = feature_frame(reviews, predictions)
    assert set(features.columns) >= {
        "text_length",
        "word_count",
        "non_ascii_share",
        "confidence",
        "predicted_label",
    }
    assert (features["text_length"] == len("a good product that works")).all()
    assert (features["word_count"] == 5).all()
    assert (features["non_ascii_share"] == 0.0).all()
    assert (features["confidence"] == 0.7).all()


@pytest.mark.integration
def test_evidently_detects_deliberate_drift_only() -> None:
    from voc.monitoring import drift

    try:
        drift.import_evidently()
    except ImportError as exc:
        pytest.skip(f"Evidently not installed: {exc}")
    rng = pd.Series(range(300))
    reference = pd.DataFrame(
        {
            "text_length": 40 + rng % 20,
            "word_count": 7 + rng % 3,
            "non_ascii_share": 0.0,
            "confidence": 0.7 + (rng % 10) / 100,
            "predicted_label": ["positive"] * 150 + ["negative"] * 150,
        }
    )
    normal = reference.copy()
    drifted = pd.DataFrame(
        {
            "text_length": 900 + rng % 20,
            "word_count": 180 + rng % 3,
            "non_ascii_share": 0.4,
            "confidence": 0.99,
            "predicted_label": ["negative"] * 300,
        }
    )
    normal_details, _ = build_report(reference, normal)
    drifted_details, _ = build_report(reference, drifted)
    assert normal_details["drift_detected"] is False
    assert drifted_details["drift_detected"] is True
    assert drifted_details["columns"]["text_length"]["drifted"] is True


def test_dag_has_all_tasks_in_order_with_retries() -> None:
    path = Path("airflow/dags/voc_daily.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    task_ids = [
        keyword.value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == "task_id" and isinstance(keyword.value, ast.Constant)
    ]
    assert task_ids == [
        "check_new_data",
        "clean",
        "load_postgres",
        "score_new_reviews",
        "extract_aspects",
        "embed_new_reviews",
        "drift_report",
    ]
    assert '"retries": 2' in path.read_text(encoding="utf-8")
