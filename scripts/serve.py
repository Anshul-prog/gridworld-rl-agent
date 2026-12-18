"""FastAPI inference server for the trained DQN policy (ONNX-backed).

See DECISION.md [PHASE-7-01] for why FastAPI, why ONNX, why these specific
endpoints, and why GreedyAgent is the fallback on inference failure.
See DECISION.md [PHASE-8-01] for why Prometheus (not logging-only) and
why slowapi for rate limiting.

Deliberately NOT using `from __future__ import annotations` here, unlike
every other module in this project — slowapi's `@limiter.limit()` wraps
`act()` in a new function object via `functools.wraps`, which copies
`__wrapped__`/`__name__`/etc. but cannot change `__globals__` (fixed at
the point a function is defined). FastAPI resolves PEP 563 deferred
string annotations using the endpoint callable's `__globals__`; for the
wrapped function that's slowapi's own module namespace, where
`ObservationRequest` doesn't exist — so `payload: ObservationRequest`
silently fails to resolve and FastAPI falls back to treating it as an
unresolvable query parameter (symptom: 422 "field required" on a
perfectly valid request body). Using real (non-deferred) annotations
sidesteps the string-eval step entirely.
"""

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import REGISTRY, Counter, Histogram, make_asgi_app
from pydantic import BaseModel, field_validator
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware
from slowapi.util import get_remote_address

from evaluation.baselines import GreedyAgent
from evaluation.reporting import load_baselines
from training.utils import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ONNX_MODEL_PATH = PROJECT_ROOT / "models" / "dqn_policy.onnx"
DQN_MODEL_PATH = PROJECT_ROOT / "models" / "dqn_best.pt"
BASELINES_PATH = PROJECT_ROOT / "logs" / "baselines.json"

OBS_DIM = 11
N_ACTIONS = 4
OBS_MIN = -1.0
OBS_MAX = 10.0

REQUEST_COUNT = Counter(
    "rl_agent_requests_total",
    "Total requests",
    labelnames=["endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "rl_agent_request_latency_seconds",
    "Request latency",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.5],
)
INFERENCE_ERRORS = Counter(
    "rl_agent_inference_errors_total",
    "Inference errors (fallback triggered)",
)


class ObservationRequest(BaseModel):
    """Request body for `POST /act`: an 11-float GridWorldEnv observation."""

    observation: list[float]

    @field_validator("observation")
    @classmethod
    def _validate_length(cls, value: list[float]) -> list[float]:
        """Reject any observation that isn't exactly 11 floats."""
        if len(value) != OBS_DIM:
            raise ValueError(
                f"observation must have exactly {OBS_DIM} values, got {len(value)}"
            )
        return value

    @field_validator("observation")
    @classmethod
    def _validate_range(cls, value: list[float]) -> list[float]:
        """Reject any observation value outside [-1.0, 10.0]."""
        for v in value:
            if not (OBS_MIN <= v <= OBS_MAX):
                raise ValueError(
                    f"observation values must be in [{OBS_MIN}, {OBS_MAX}], got {v}"
                )
        return value


class ActionResponse(BaseModel):
    """Response body for `POST /act`."""

    action: int
    q_values: list[float]
    model_version: str


def _load_commit(checkpoint_path: Path) -> str:
    """Read the `"commit"` field from a `DQNAgent` checkpoint, tolerating legacy files.

    Mirrors `DQNAgent.load()`'s own dual-format handling (agents/dqn.py,
    DECISION.md [PHASE-6-01]) without needing to construct a full agent
    just to read one string.
    """
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "commit" in checkpoint:
        commit: str = checkpoint.get("commit", "unknown")
        return commit
    return "unknown (legacy checkpoint)"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the ONNX session, fallback agent, baselines, and checkpoint metadata once at startup."""
    app.state.start_time = time.monotonic()
    app.state.onnx_session = ort.InferenceSession(
        str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"]
    )
    app.state.fallback_agent = GreedyAgent()
    app.state.baselines = load_baselines(BASELINES_PATH)
    app.state.commit = _load_commit(DQN_MODEL_PATH)

    logger.info("Startup complete - serving model trained at commit %s", app.state.commit)
    yield
    logger.info("Shutting down")


limiter = Limiter(key_func=get_remote_address)


async def _rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    """Return 429 with the exact message requested, not slowapi's default wording."""
    return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded"})


app = FastAPI(title="GridWorld DQN Inference Service", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_handler)  # type: ignore[arg-type]
app.add_middleware(SlowAPIMiddleware)

# Mounted as a sub-application, not a route, so it isn't subject to the
# /act rate limiter and doesn't need Pydantic request/response models —
# make_asgi_app() serves Prometheus's own plaintext exposition format,
# reading from the same global REGISTRY the Counter/Histogram above
# registered themselves into.
app.mount("/metrics", make_asgi_app(registry=REGISTRY))


@app.post("/act", response_model=ActionResponse)
@limiter.limit("100/minute")
async def act(
    payload: ObservationRequest, request: Request, response: Response
) -> ActionResponse:
    """Return the greedy DQN action for `payload.observation`.

    Falls back to `GreedyAgent` (and sets the `X-Fallback: true` response
    header, with `q_values` left empty) if ONNX inference raises for any
    reason — including an unexpected output shape from the ONNX session,
    which is checked explicitly and logged as a WARNING before triggering
    the same fallback path — rather than returning a 500.
    """
    start_time = time.perf_counter()
    state = request.app.state
    obs_batch = np.array([payload.observation], dtype=np.float32)

    status = "ok"
    try:
        q_values_out = state.onnx_session.run(["q_values"], {"obs": obs_batch})[0]
        if q_values_out.shape != (1, N_ACTIONS):
            logger.warning(
                "ONNX output shape mismatch: expected (1, %d), got %s",
                N_ACTIONS,
                q_values_out.shape,
            )
            raise ValueError(f"Unexpected ONNX output shape: {q_values_out.shape}")
        action = int(np.argmax(q_values_out[0]))
        q_values = [float(v) for v in q_values_out[0]]
    except Exception:
        logger.error("ONNX inference failed; falling back to GreedyAgent", exc_info=True)
        INFERENCE_ERRORS.inc()
        obs_array = np.array(payload.observation, dtype=np.float32)
        action = state.fallback_agent.act(obs_array, {})
        q_values = []
        response.headers["X-Fallback"] = "true"
        status = "fallback"

    REQUEST_LATENCY.observe(time.perf_counter() - start_time)
    REQUEST_COUNT.labels(endpoint="/act", status=status).inc()

    return ActionResponse(action=action, q_values=q_values, model_version=state.commit)


@app.get("/health")
async def health(request: Request) -> dict[str, Any]:
    """Report service status, which model is serving, and uptime."""
    state = request.app.state
    REQUEST_COUNT.labels(endpoint="/health", status="ok").inc()
    return {
        "status": "ok",
        "model": "dqn",
        "commit": state.commit,
        "uptime_seconds": time.monotonic() - state.start_time,
    }


@app.get("/baselines")
async def baselines(request: Request) -> dict[str, dict[str, float]]:
    """Return the Phase 2 baseline comparison results from `logs/baselines.json`."""
    result: dict[str, dict[str, float]] = request.app.state.baselines
    return result
