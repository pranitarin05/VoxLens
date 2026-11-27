"""Phase 12: read-only 1,000-row smoke check across the main pipeline stages.

Everything measured here is written to results/smoke.json. The script never
writes to Postgres (the production corpus is left untouched).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg
from fastapi.testclient import TestClient

from voc.api.deps import Settings
from voc.api.main import create_app
from voc.db.load import database_url
from voc.models.tfidf import load_model, predict_proba
from voc.monitoring.drift import build_report

SMOKE_DIR = Path("data/processed")
INPUT = SMOKE_DIR / "smoke_input.parquet"
ASPECTS = SMOKE_DIR / "smoke_aspects.parquet"
OUT = Path("results/smoke.json")


class FakeModel:
    name = "tfidf"
    version = "tfidf-logreg-v1"

    def predict(self, texts: list[str]) -> list[tuple[str, dict[str, float]]]:
        return [("positive", {"negative": 0.1, "neutral": 0.2, "positive": 0.7}) for _ in texts]


class FakeRegistry:
    production = "tfidf"

    def get(self, name: str) -> FakeModel:
        return FakeModel()

    def info(self) -> list[dict[str, str]]:
        return [{"name": "tfidf", "version": "tfidf-logreg-v1"}]


class FakeAspects:
    def extract(self, texts: list[str]) -> list[list[dict[str, str]]]:
        return [[] for _ in texts]


def timed(stage: str, fn: Any) -> tuple[Any, float]:
    """Run a stage and return (result, elapsed_ms)."""
    started = time.perf_counter()
    result = fn()
    return result, round((time.perf_counter() - started) * 1000, 2)


def main(n: int = 1000) -> None:
    """Run the smoke pipeline and write measured results."""
    started = time.perf_counter()
    stages: dict[str, dict[str, Any]] = {}

    def prepare_input() -> pd.DataFrame:
        frame = pd.read_parquet(SMOKE_DIR / "val_20k.parquet").head(n)
        SMOKE_DIR.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(INPUT, index=False)
        return frame

    source, clean_ms = timed("clean", prepare_input)
    stages["clean"] = {"rows": len(source), "ms": clean_ms}

    model = load_model()
    _, scoring_ms = timed(
        "score", lambda: [predict_proba(text, model) for text in source["clean_text"]]
    )
    stages["score"] = {"rows": len(source), "ms": scoring_ms}

    aspect_count = 0
    if ASPECTS.exists():
        ASPECTS.unlink()
    command = [
        sys.executable,
        "-m",
        "voc.nlp.aspects",
        "extract",
        "--reviews",
        str(INPUT),
        "--out",
        str(ASPECTS),
        "--limit",
        "50",
    ]
    _, aspect_ms = timed(
        "aspects", lambda: subprocess.run(command, check=True, capture_output=True)
    )
    if ASPECTS.exists():
        aspect_count = len(pd.read_parquet(ASPECTS))
    stages["aspects"] = {"rows": aspect_count, "ms": aspect_ms}

    reference = pd.DataFrame(
        {
            "text_length": [100, 120, 90, 110] * 25,
            "word_count": [18, 20, 16, 19] * 25,
            "non_ascii_share": [0.0] * 100,
            "confidence": [0.7, 0.8, 0.75, 0.72] * 25,
            "predicted_label": ["positive"] * 100,
        }
    )
    current = reference.copy()
    (details, _html), drift_ms = timed("drift", lambda: build_report(reference, current))
    stages["drift"] = {
        "drift_detected": details["drift_detected"],
        "ms": drift_ms,
    }

    app = create_app(
        settings=Settings(),
        registry_factory=lambda _settings: FakeRegistry(),
        aspect_factory=lambda _registry, _settings: FakeAspects(),
        rag_factory=lambda _settings: None,
        db_ping=lambda: True,
        request_sink=lambda records: True,
    )
    with TestClient(app) as client:
        health = client.get("/health")
        predict = client.post("/v1/predict", json={"text": "Great battery life"})
        ask = client.post("/v1/ask", json={"question": "How many reviews?"})
    stages["api"] = {
        "health": health.status_code,
        "predict": predict.status_code,
        "ask_disabled": ask.status_code,
        "label": predict.json().get("label"),
    }

    try:
        with (
            psycopg.connect(database_url(), connect_timeout=2) as conn,
            conn.cursor() as cur,
        ):
            cur.execute("SELECT count(*) FROM reviews")
            db_reviews = cur.fetchone()[0]
        stages["db_readonly"] = {"reviews": db_reviews}
    except Exception as exc:  # noqa: BLE001 - smoke works without Docker Postgres
        stages["db_readonly"] = {"error": str(exc)}

    elapsed = time.perf_counter() - started
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_requested": n,
        "elapsed_s": round(elapsed, 2),
        "stages": stages,
        "writes_to_database": False,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    assert stages["clean"]["rows"] == n
    assert stages["score"]["rows"] == n
    assert stages["api"]["health"] == 200
    assert stages["api"]["predict"] == 200
    assert stages["api"]["ask_disabled"] == 501
    assert elapsed < 300, f"smoke took {elapsed:.1f}s (target < 300s)"
    print(f"smoke OK: {n} rows in {elapsed:.1f}s -> {OUT}")


if __name__ == "__main__":
    import typer

    typer.run(main)
