"""Phase 11 backend: dashboard endpoints and CORS."""

from __future__ import annotations

from fastapi.testclient import TestClient

from voc.api.deps import Settings
from voc.api.main import create_app, read_comparison

PROBS = {"negative": 0.1, "neutral": 0.2, "positive": 0.7}


class FakeModel:
    name = "distilbert"
    version = "distilbert-60k-v1"

    def predict(self, texts: list[str]) -> list[tuple[str, dict[str, float]]]:
        return [("positive", dict(PROBS)) for _ in texts]


class FakeRegistry:
    production = "distilbert"

    def get(self, name: str) -> FakeModel:
        return FakeModel()

    def info(self) -> list[dict[str, str]]:
        return [{"name": "distilbert", "version": "distilbert-60k-v1"}]


class FakeAspects:
    def extract(self, texts: list[str]) -> list[list[dict[str, str]]]:
        return [[] for _ in texts]


class FakeCursor:
    def __init__(self, row: tuple | None) -> None:
        self.row = row

    def execute(self, sql: str, params: list | None = None) -> None:
        assert "drift_reports" in sql
        assert "ORDER BY id DESC LIMIT 1" in sql

    def fetchone(self) -> tuple | None:
        return self.row

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(self, *args: object) -> bool:
        return False


class FakeConn:
    def __init__(self, row: tuple | None = None) -> None:
        self.row = row

    def cursor(self) -> FakeCursor:
        return FakeCursor(self.row)

    def __enter__(self) -> FakeConn:
        return self

    def __exit__(self, *args: object) -> bool:
        return False


def make_client(row: tuple | None = None, origins: str = "*") -> TestClient:
    app = create_app(
        settings=Settings(cors_origins=origins),
        registry_factory=lambda _settings: FakeRegistry(),
        aspect_factory=lambda _registry, _settings: FakeAspects(),
        rag_factory=lambda _settings: None,
        db_ping=lambda: True,
        request_sink=lambda records: True,
        conn_factory=lambda: FakeConn(row),
    )
    return TestClient(app)


def test_read_comparison_converts_numbers() -> None:
    rows = read_comparison(dataset="llm_test_1500")
    assert rows
    assert all(row["dataset"] == "llm_test_1500" for row in rows)
    assert all(isinstance(row["macro_f1"], float) for row in rows)


def test_model_comparison_endpoint() -> None:
    with make_client() as client:
        response = client.get("/v1/model-comparison", params={"dataset": "llm_test_1500"})
    assert response.status_code == 200
    body = response.json()
    assert body["path"] == "results/model_comparison.csv"
    assert {"model_name", "macro_f1", "single_p95_ms"}.issubset(body["rows"][0])


def test_drift_latest_endpoint_with_and_without_report() -> None:
    row = (
        7,
        "2026-01-01T00:00:00Z",
        "2026-01-02T00:00:00Z",
        True,
        {"drift_share": 0.6},
        "r.html",
        None,
    )
    with make_client(row) as client:
        result = client.get("/v1/drift/latest").json()["report"]
    assert result["id"] == 7
    assert result["drift_detected"] is True
    assert result["details"]["drift_share"] == 0.6
    with make_client() as client:
        assert client.get("/v1/drift/latest").json() == {"report": None}


def test_cors_preflight_for_configured_origin() -> None:
    with make_client(origins="http://localhost:5173") as client:
        response = client.options(
            "/v1/predict",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
