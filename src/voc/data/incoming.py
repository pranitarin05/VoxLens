"""PRD 11: deterministic incoming batches (one normal, one deliberately drifted).

Generated rows reuse real products but get new review ids and timestamps, so the
idempotent Postgres loader can insert them on every fresh run without duplicating
the original corpus.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

SOURCE = Path("data/processed/reviews.parquet")
OUT_DIR = Path("data/incoming")
PREPARED = Path("data/processed/incoming_clean.parquet")
COLUMNS = [
    "review_id",
    "product_id",
    "category",
    "rating",
    "label",
    "title",
    "text",
    "clean_text",
    "reviewed_at",
    "split",
]

app = typer.Typer(add_completion=False, help="PRD 11: simulate incoming review batches.")


def _drift_text(text: str) -> str:
    """Deliberately shift length, non-ASCII share and sentiment cues."""
    value = str(text)
    return ("★" * 300) + (value.upper() + " TERRIBLE PRODUCT ") * 8


def build_batch(
    source: pd.DataFrame,
    *,
    n: int,
    seed: int,
    drifted: bool,
    batch_id: str,
    day_offset: int = 0,
) -> pd.DataFrame:
    """Create a deterministic batch of new reviews from a source frame."""
    missing = [column for column in COLUMNS if column not in source.columns]
    if missing:
        raise ValueError(f"source parquet missing columns: {missing}")
    pool = source[source["split"] == "val"]
    if pool.empty:
        pool = source
    frame = pool.sample(n=min(int(n), len(pool)), random_state=seed).reset_index(drop=True)
    frame["review_id"] = [
        hashlib.sha256(f"incoming|{batch_id}|{seed}|{row}|{base}".encode()).hexdigest()[:32]
        for row, base in enumerate(frame["review_id"].tolist())
    ]
    if drifted:
        frame["text"] = frame["text"].fillna("").map(_drift_text)
        frame["clean_text"] = frame["text"]
        frame["title"] = "DRIFTED " + frame["title"].fillna("").astype(str)
    source_time = pd.to_datetime(source["reviewed_at"], utc=True).max()
    if pd.isna(source_time):
        source_time = pd.Timestamp("2024-01-01", tz="UTC")
    frame["reviewed_at"] = pd.Timestamp(source_time) + pd.Timedelta(days=day_offset)
    frame["split"] = "incoming"
    return frame.loc[:, COLUMNS]


def generate(
    *, source: Path = SOURCE, out_dir: Path = OUT_DIR, n: int = 300, seed: int = 42
) -> dict[str, int]:
    """Write both batches; existing files are left untouched (idempotent)."""
    frame = pd.read_parquet(source)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, int] = {}
    for drifted, filename in ((False, "batch_normal.parquet"), (True, "batch_drifted.parquet")):
        path = out_dir / filename
        if path.exists():
            written[filename] = len(pd.read_parquet(path))
            continue
        batch = build_batch(
            frame,
            n=n,
            seed=seed,
            drifted=drifted,
            batch_id=filename,
            day_offset=1 if drifted else 0,
        )
        batch.to_parquet(path, index=False)
        written[filename] = len(batch)
    return written


def prepare(*, in_dir: Path = OUT_DIR, out: Path = PREPARED) -> pd.DataFrame:
    """Validate and concatenate the latest incoming batches into one parquet."""
    paths = sorted(in_dir.glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"no parquet files in {in_dir}")
    frames = [pd.read_parquet(path) for path in paths]
    frame = pd.concat(frames, ignore_index=True)
    missing = [column for column in COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"incoming batch missing columns: {missing}")
    frame = frame.drop_duplicates(subset="review_id").loc[:, COLUMNS]
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    return frame


@app.command("generate")
def generate_cmd(
    source: Annotated[Path, typer.Option()] = SOURCE,
    out_dir: Annotated[Path, typer.Option()] = OUT_DIR,
    n: Annotated[int, typer.Option(help="rows per batch")] = 300,
    seed: Annotated[int, typer.Option()] = 42,
) -> None:
    """Create the normal and drifted demo batches."""
    written = generate(source=source, out_dir=out_dir, n=n, seed=seed)
    for filename, count in written.items():
        typer.echo(f"{filename}: {count} rows")


@app.command("check")
def check_cmd(
    in_dir: Annotated[Path, typer.Option()] = OUT_DIR,
) -> None:
    """Log incoming file row counts (Airflow check_new_data task)."""
    paths = sorted(in_dir.glob("*.parquet"))
    if not paths:
        raise typer.Exit("no incoming parquet files")
    for path in paths:
        typer.echo(f"{path.name}: {len(pd.read_parquet(path))} rows")


@app.command("prepare")
def prepare_cmd(
    in_dir: Annotated[Path, typer.Option()] = OUT_DIR,
    out: Annotated[Path, typer.Option()] = PREPARED,
) -> None:
    """Validate and merge incoming batches into one loadable parquet."""
    frame = prepare(in_dir=in_dir, out=out)
    typer.echo(f"{out}: {len(frame)} rows")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
