"""Integration tests for scripts/serve.py using FastAPI's TestClient (no real server)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from scripts.serve import app


def test_health_endpoint() -> None:
    """GET /health returns 200 and includes a "status" key."""
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert "status" in response.json()


def test_baselines_endpoint() -> None:
    """GET /baselines returns 200 and includes a "Random" key."""
    with TestClient(app) as client:
        response = client.get("/baselines")
        assert response.status_code == 200
        assert "Random" in response.json()


def test_act_valid_input() -> None:
    """POST /act with a valid 11-float observation returns a valid action and 4 q_values."""
    with TestClient(app) as client:
        response = client.post("/act", json={"observation": [0.0] * 11})
        assert response.status_code == 200
        body = response.json()
        assert body["action"] in {0, 1, 2, 3}
        assert len(body["q_values"]) == 4


def test_act_invalid_length() -> None:
    """POST /act with only 5 floats returns 422."""
    with TestClient(app) as client:
        response = client.post("/act", json={"observation": [0.0] * 5})
        assert response.status_code == 422


def test_act_invalid_range() -> None:
    """POST /act with an out-of-range value (999.0) returns 422."""
    with TestClient(app) as client:
        obs = [0.0] * 10 + [999.0]
        response = client.post("/act", json={"observation": obs})
        assert response.status_code == 422
