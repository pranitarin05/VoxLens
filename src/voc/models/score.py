"""PRD 11: batch scoring with the production model into ``predictions``.

The scorer is idempotent: rows already scored by the same model version are
skipped by ``ON CONFLICT DO NOTHING``. The model loader lives behind a callable
so unit tests can inject a fake predictor without torch.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import psycopg
import typer

from voc.db.load import database_url

DEFAULT_PARQUET = Path("data/processed/incoming_clean.parquet")
DEFAULT_MODEL_DIR = Path("models/distilbert-60k")
DEFAULT_VERSION = "distilbert-60k-v1"
LABELS = ("negative", "neutral", "positive")

PredictFn = Callable[[Sequence[str]], list[tuple[str, dict[str, float]]]]

app = typer.Typer(add_completion=False, help="PRD 11: score new reviews with the production model.")


def load_predict_fn(model_dir: Path = DEFAULT_MODEL_DIR) -> PredictFn:
    """Load the saved transformer and return a labelled predict callable."""
    from voc.models.transformer import load_model

    model, tokenizer = load_model(model_dir)
    import torch

    def predict(texts: Sequence[str]) -> list[tuple[str, dict[str, float]]]:
        encoded = tokenizer(
            list(texts), truncation=True, max_length=128, padding=True, return_tensors="pt"
        )
        with torch.inference_mode():
            logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1).numpy()
        return [
            (
                LABELS[int(index)],
                {label: float(value) for label, value in zip(LABELS, row, strict=True)},
            )
            for index, row in zip(np.argmax(probs, axis=1), probs, strict=True)
        ]

    return predict


def score_frame(
    frame: pd.DataFrame,
    predict_fn: PredictFn,
    *,
    model_name: str = "distilbert",
    model_version: str = DEFAULT_VERSION,
    conn: psycopg.Connection | None = None,
    batch_size: int = 64,
) -> int:
    """Insert missing predictions; returns the number of rows inserted."""
    required = {"review_id", "clean_text"}
    if not required.issubset(frame.columns):
        missing = sorted(required - set(frame.columns))
        raise ValueError(f"scoring parquet missing columns: {missing}")
    owns = conn is None
    conn = conn or psycopg.connect(database_url())
    inserts: list[tuple[Any, ...]] = []
    try:
        texts = frame["clean_text"].fillna("").astype(str).tolist()
        ids = frame["review_id"].astype(str).tolist()
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            predictions = predict_fn(chunk)
            if len(predictions) != len(chunk):
                raise ValueError("predict_fn returned the wrong number of rows")
            for review_id, (label, probs) in zip(
                ids[start : start + batch_size], predictions, strict=True
            ):
                inserts.append(
                    (
                        review_id,
                        model_name,
                        model_version,
                        label,
                        float(probs.get("negative", 0.0)),
                        float(probs.get("neutral", 0.0)),
                        float(probs.get("positive", 0.0)),
                    )
                )
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO predictions (
                  review_id, model_name, model_version, label,
                  p_negative, p_neutral, p_positive
                ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (review_id, model_name, model_version) DO NOTHING
                """,
                inserts,
            )
        conn.commit()
        return len(inserts)
    finally:
        if owns:
            conn.close()


@app.command()
def score_cmd(
    parquet: Annotated[Path, typer.Option()] = DEFAULT_PARQUET,
    model_dir: Annotated[Path, typer.Option()] = DEFAULT_MODEL_DIR,
    model_version: Annotated[str, typer.Option()] = DEFAULT_VERSION,
) -> None:
    """Score a parquet file and log attempted inserts."""
    frame = pd.read_parquet(parquet)
    inserted = score_frame(
        frame,
        load_predict_fn(model_dir),
        model_version=model_version,
    )
    typer.echo(f"predictions attempted={inserted} parquet={parquet}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
