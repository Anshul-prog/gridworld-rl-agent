"""Latency benchmark for POST /act using FastAPI's TestClient (no real server needed)."""

from __future__ import annotations

import logging
import time

from fastapi.testclient import TestClient

from scripts.serve import app
from training.utils import setup_logging

logger = logging.getLogger(__name__)

N_REQUESTS = 1000
P95_THRESHOLD_MS = 50.0


def run_benchmark(n_requests: int = N_REQUESTS) -> dict[str, float]:
    """Send `n_requests` POST /act requests and return p50/p95/p99 latency in milliseconds.

    Args:
        n_requests: Number of sequential requests to send.

    Returns:
        A dict with keys `"p50"`, `"p95"`, `"p99"`, each a latency in ms.
    """
    latencies_ms: list[float] = []
    payload = {"observation": [0.0] * 11}

    with TestClient(app) as client:
        for _ in range(n_requests):
            start = time.perf_counter()
            response = client.post("/act", json=payload)
            elapsed_ms = (time.perf_counter() - start) * 1000
            assert response.status_code == 200
            latencies_ms.append(elapsed_ms)

    latencies_ms.sort()
    n = len(latencies_ms)
    return {
        "p50": latencies_ms[int(n * 0.50)],
        "p95": latencies_ms[int(n * 0.95)],
        "p99": latencies_ms[int(n * 0.99)],
    }


def main() -> None:
    """Run the benchmark, log p50/p95/p99, and assert p95 is within the latency budget."""
    setup_logging()
    # httpx (TestClient's transport) logs one INFO line per request by
    # default, which would otherwise bury the actual benchmark result under
    # 1000 near-identical lines.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    results = run_benchmark(N_REQUESTS)

    logger.info(
        "Latency over %d requests: p50=%.2fms p95=%.2fms p99=%.2fms",
        N_REQUESTS,
        results["p50"],
        results["p95"],
        results["p99"],
    )

    assert results["p95"] < P95_THRESHOLD_MS, (
        f"p95 latency {results['p95']:.2f}ms exceeds the {P95_THRESHOLD_MS}ms budget"
    )
    logger.info("p95 latency within %.0fms budget - OK", P95_THRESHOLD_MS)


if __name__ == "__main__":
    main()
