# RUNBOOK.md

> Operational reference for the GridWorld DQN inference service
> (`scripts/serve.py`). See [DECISION.md](../DECISION.md) for *why* the
> system is built this way; this file is about *what to do* when
> operating it.

---

## Deployment

### Build and run the Docker container

```bash
# From the project root. Requires models/dqn_policy.onnx, models/dqn_best.pt,
# and logs/baselines.json to already exist — see "Model Updates" below if
# any are missing.
docker build -t rl-agent-serve .
docker run -p 8000:8000 rl-agent-serve
```

The service listens on port 8000 inside the container (`EXPOSE 8000` in the
`Dockerfile`); `-p 8000:8000` maps it to the same port on the host.

### Environment variables

None required — every configuration value (model paths, observation
bounds, rate limit) is a code-level default in `scripts/serve.py`. There
is nothing to set before running.

### Health check command

```bash
curl -s http://localhost:8000/health
```

Expected response (HTTP 200):

```json
{"status": "ok", "model": "dqn", "commit": "<short-hash>", "uptime_seconds": 12.3}
```

For scripted health checks (CI, container orchestrators), check the HTTP
status code — `200` means healthy, anything else means the process is up
but something in `lifespan()` startup failed (see "Debugging" below).

---

## Monitoring

### What metrics to watch

All metrics are exposed in Prometheus text format at `GET /metrics`
(mounted via `prometheus_client.make_asgi_app()` — see
[DECISION.md \[PHASE-8-01\]](../DECISION.md)):

| Metric | Type | What it tells you |
|---|---|---|
| `rl_agent_requests_total{endpoint, status}` | Counter | Request volume, split by endpoint and outcome (`status="ok"` or `"fallback"` for `/act`). Watch the `fallback` rate specifically — it should normally be ~0. |
| `rl_agent_request_latency_seconds` | Histogram | `/act` latency distribution. Use `histogram_quantile(0.95, rate(rl_agent_request_latency_seconds_bucket[5m]))` in PromQL for a rolling p95. |
| `rl_agent_inference_errors_total` | Counter | Count of ONNX inference failures that triggered the `GreedyAgent` fallback (includes the shape-mismatch check in the `/act` handler). Should stay at (or very near) 0 in steady state. |

### Alert thresholds

- **p95 latency > 100ms** — sustained. (The verified baseline from
  Phase 7's benchmark was ~1.5ms; 100ms is a wide margin, so sustained
  breach means real degradation — CPU contention, a much larger model,
  or the fallback path being hit disproportionately, since `GreedyAgent`
  still does real Python-level computation per request.)
- **error_rate > 1%** — i.e. `rate(rl_agent_inference_errors_total[5m]) /
  rate(rl_agent_requests_total{endpoint="/act"}[5m]) > 0.01`. Any
  sustained non-zero rate is worth investigating; 1% is the
  page-someone threshold, not the investigate-someday threshold.
- **success_rate drop > 5%** — this one isn't captured by the metrics
  above (those measure *service* health, not *model quality*). Track it
  by periodically re-running `python -m evaluation.eval --model-path
  models/dqn_best.pt --n-episodes 200` and comparing `success_rate`
  against the last known-good baseline (`logs/baselines.json`'s numbers,
  or the value recorded at the last successful deploy). A >5-point drop
  means the deployed model itself is underperforming, not that the
  service is broken — see "If model performance degrades" below.

### How to read TensorBoard training logs

```bash
tensorboard --logdir logs/
```

Then open `http://localhost:6006`. Each training run writes to its own
timestamped subdirectory (`logs/dqn_<YYYYMMDD_HHMMSS>/`, from
`training/train.py`'s `SummaryWriter`). Key scalars: `train/episode_reward`,
`train/epsilon`, `train/loss`, `eval/mean_reward`, `eval/success_rate`, and
`eval/baseline_<Random|Greedy|Oracle>_mean_reward` for the same plot to
compare against baselines directly.

---

## Debugging

### If `/health` returns non-200 (or the process won't start)

1. Check the process's stdout/stderr (or `docker logs <container>`) for
   the `lifespan()` startup log line: `"Startup complete - serving model
   trained at commit %s"`. If it never appears, startup failed before
   reaching that line.
2. Confirm the three files `lifespan()` loads actually exist at the
   expected paths: `models/dqn_policy.onnx`, `models/dqn_best.pt`,
   `logs/baselines.json`. A missing `dqn_policy.onnx` is the single most
   likely cause — see "Model Updates" to regenerate it.
3. If `onnxruntime.InferenceSession(...)` itself raises, the `.onnx` file
   is likely corrupted or was only partially written (e.g., a build was
   interrupted mid-copy). Re-run `python -m scripts.export_onnx` and
   redeploy.

### If `rl_agent_inference_errors_total` spikes

1. Check the service logs for `ERROR` entries logged by the `/act`
   handler's `except Exception` block (`exc_info=True`, so a full
   traceback is present) — this names the actual exception.
2. If the log instead shows a `WARNING` about `"ONNX output shape
   mismatch"` immediately before the `ERROR`, the ONNX session is
   returning a differently-shaped output than expected (1, 4) — this
   points at a mismatched or corrupted `dqn_policy.onnx` (e.g., exported
   from a `QNetwork` with the wrong `n_actions`, or a stale file left
   over from before an environment/action-space change). Re-export.
3. Every error, regardless of cause, falls back to `GreedyAgent` — check
   whether `X-Fallback: true` response headers are correlating with the
   errors (they should, 1:1) to confirm the fallback path itself is
   working as intended and callers are getting a degraded-but-valid
   response rather than a 500.

### If model performance degrades

1. Confirm it's the *model*, not the *service*: re-run `python -m
   evaluation.eval --model-path models/dqn_best.pt --n-episodes 200` and
   compare `success_rate`/`mean_reward` against `logs/baselines.json`
   and past known-good numbers.
2. Check `scripts/reproduce.py` against the training run that produced
   the currently-deployed checkpoint (if you have its Hydra output
   directory) — confirm the deployed `commit` (from `/health`) matches
   what you expect, and that nothing was silently retrained or
   re-exported from a different codepath.
3. If the model genuinely regressed, roll back — see "How to roll back"
   below — while investigating separately, rather than leaving a
   degraded model serving traffic during the investigation.

---

## Model Updates

### How to retrain

```bash
python -m training.train          # DQN — writes models/dqn_best.pt
python -m training.train_ppo      # PPO — writes models/ppo_best.zip (not served yet)
```

`training/train.py` seeds everything via `set_seed(cfg.seed)` and its own
`env.reset(seed=cfg.seed)` (see [DECISION.md \[PHASE-6-01\]](../DECISION.md))
— the same config and seed reproduce the same checkpoint.

### How to re-export ONNX

```bash
python -m scripts.export_onnx
```

Always re-run this after retraining — `models/dqn_policy.onnx` is a
separate artifact from `models/dqn_best.pt` and is **not** regenerated
automatically. The script itself asserts numerical parity (PyTorch vs.
ONNX Runtime, tolerance 1e-5) before declaring success, so a passing run
means the exported file is safe to deploy.

### How to roll back

There is no automatic versioning of `models/dqn_policy.onnx` — rolling
back means having kept a copy of the previous file:

1. Before deploying a new export, copy the current one aside:
   `cp models/dqn_policy.onnx models/dqn_policy.onnx.bak`.
2. To roll back: restore the `.bak` copy over `models/dqn_policy.onnx`,
   then restart the server process (`lifespan()` only loads the ONNX
   session once at startup — a running process will keep serving the
   *old* model in memory even after the file on disk changes, so a
   restart is required for a rollback to actually take effect).
3. Confirm the rollback via `GET /health`'s `commit` field — it should
   report the previous, known-good git commit hash (embedded in
   `models/dqn_best.pt` at training time, see
   [DECISION.md \[PHASE-6-01\]](../DECISION.md)).

---

## Common Issues

- **`ModuleNotFoundError` when running a script directly** — use
  `python -m scripts.export_onnx` (or `python -m training.train`, etc.),
  not `python scripts/export_onnx.py`. This project isn't pip-installed
  in most local dev setups, so plain script execution doesn't add the
  repository root to `sys.path`; `python -m` does.
- **Checkpoint format mismatch** — `DQNAgent.load()` (`agents/dqn.py`) is
  backward-compatible: it handles both the current
  `{"weights", "commit", "config"}` checkpoint format and legacy bare
  `state_dict` files from before Phase 6, automatically. No action
  needed; a legacy file just logs `commit: "unknown (legacy checkpoint)"`
  instead of a real hash. See [DECISION.md \[PHASE-6-01\]](../DECISION.md).
- **protobuf conflict** (`ImportError: cannot import name 'runtime_version'
  from 'google.protobuf'`, usually surfacing via `tensorboard`) — run
  `pip install --upgrade protobuf`. This is an environment/dependency
  issue, not a bug in this codebase.
- **`scripts/benchmark.py` fails partway through after Phase 8** — the
  new rate limiter (100 requests/minute per IP, `scripts/serve.py`) will
  reject requests past #100 with a 429 within the same minute, since the
  benchmark sends 1000 requests back-to-back from what the limiter sees
  as a single client. This is expected given the rate limit's own
  design, not a service bug — the benchmark script itself was not
  updated to account for it.
