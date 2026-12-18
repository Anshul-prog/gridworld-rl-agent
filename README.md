## RL Agent — Beats Every Baseline

This project trains a reinforcement learning agent to navigate a custom 10x10 GridWorld with randomly-placed hazards, using two independently-built algorithms — a DQN implemented entirely from scratch (replay buffer, target network, Bellman backpropagation, no RL libraries) and PPO via Stable-Baselines3, tuned with a 30-trial Optuna search. Both trained agents reach a **97.5% success rate**, decisively beating the Random (18.0%) and Greedy (89.5%) baselines on every metric — reward, success rate, and steps-to-goal — while closing nearly the entire gap to a BFS Oracle (100%), an intentionally-unfair reference agent with privileged access to hazard positions the trained agents never observe. The whole pipeline — training, hyperparameter tuning, baseline comparison, ONNX export, and a monitored FastAPI serving layer — is reproducible end to end from a single seed.

## What it looks like

![Trained vs untrained DQN on the same hazard layout](docs/media/trained_vs_untrained.gif)

Both panels run the same hazard layout (seed 42), so the only difference is the policy. The trained DQN reaches the goal in 18 steps for +8.3 reward. The untrained network — identical architecture, random initial weights, same greedy action rule — never leaves the start cell: its Q-values are arbitrary, so `argmax` locks onto one direction, and since a blocked move doesn't change the observation it keeps choosing that same direction. Left to run the full episode it scores -220.0, truncated at 200 steps.

Regenerate with `python -m scripts.record_episode`.

### Reward vs episode

![DQN reward vs episode](docs/media/reward_curve.png)

Learning is essentially over within ~200 episodes (see inset): the 100-episode moving average climbs from -10.5 to +7.5 and then tracks just under the Oracle line for the rest of the run. Two things worth noting rather than smoothing over:

- **The greedy eval at episode 2000 collapses** to -44.4 mean reward / 67% success, then recovers to +7.7 / 100% by episode 2500. Periodic eval catches instability that the training-reward average hides.
- **Exploration ends almost immediately.** Epsilon decays per `act()` call rather than per episode, so it reaches its 0.05 floor within roughly the first 20 episodes — visible as the near-vertical drop in the lower strip.

Regenerate with `python -m scripts.plot_training_curve` (reads the TensorBoard run in `logs/`, which training writes locally and `.gitignore` excludes).

## Results

| Agent | Success Rate | Mean Reward | Mean Steps |
|---|---|---|---|
| Random | 18.0% | -46.462 | 187.15 |
| Greedy | 89.5% | -15.924 | 38.63 |
| Oracle | 100.0% | 8.300 | 18.00 |
| DQN | 97.5% | 7.591 | 22.56 |
| PPO | 97.5% | 6.628 | 22.55 |

"Beats every baseline" means DQN and PPO both outperform the two *fair* baselines (Random, Greedy) on every metric — Oracle is deliberately not a bar to clear, since it cheats by seeing hazard positions the trained agents never observe, and instead serves as the reference ceiling both agents land within ~2.5 points of.

## Architecture

```mermaid
flowchart TB
    subgraph Training["Training Path"]
        CFG["configs/*.yaml"] --> TRAINPY["training/train.py<br/>training/train_ppo.py"]
        TRAINPY --> AGENTCLS["DQNAgent / PPOAgent"]
        AGENTCLS <--> ENVCLS["envs/GridWorldEnv"]
        AGENTCLS --> MODELS[("models/")]
    end

    subgraph Serving["Serving Path"]
        MODELS --> EXPORT["scripts/export_onnx.py"]
        EXPORT --> ONNX["models/dqn_policy.onnx"]
        ONNX --> SERVE["scripts/serve.py"]
        SERVE --> ACT["POST /act"]
    end

    subgraph Evaluation["Evaluation Path"]
        BASE["evaluation/baselines.py"] --> METRICS["evaluation/metrics.py"]
        AGENTCLS -.-> METRICS
        METRICS --> TABLE["Comparison Table<br/>Random / Greedy / Oracle / DQN / PPO"]
    end
```

## Quickstart

### Training

```bash
pip install -e ".[dev]"
python -m training.train          # DQN, 3000 episodes
python -m training.train_ppo      # PPO, 150k timesteps
```

### Evaluation

```bash
python -m evaluation.eval --model-path models/dqn_best.pt --n-episodes 100
python -m evaluation.run_baselines
```

### Serving

```bash
python -m scripts.export_onnx      # Export to ONNX
uvicorn scripts.serve:app --reload # Start API server
# POST http://localhost:8000/act
# GET  http://localhost:8000/health
# GET  http://localhost:8000/metrics
```

### Docker

```bash
docker build -t rl-agent .
docker run -p 8000:8000 rl-agent
```

> All commands above are run as `python -m <module>`, not `python
> <path>.py` — see [docs/RUNBOOK.md](docs/RUNBOOK.md) "Common Issues" for why.

## Project Structure

| Folder | Description |
|---|---|
| `envs/` | Custom Gymnasium environment — `GridWorldEnv`, a 10x10 grid with stochastic hazards |
| `agents/` | RL algorithm implementations — `DQNAgent` (from scratch) and `PPOAgent` (Stable-Baselines3 wrapper) |
| `training/` | Training loops, Optuna tuning, and reproducibility/logging utilities |
| `evaluation/` | Baseline agents, evaluation metrics, and shared comparison-table/reporting helpers |
| `configs/` | Hydra and Optuna-produced YAML configs (`dqn_default.yaml`, `ppo_best.yaml`) |
| `models/` | Saved checkpoints — `dqn_best.pt`, `ppo_best.zip`, and the exported `dqn_policy.onnx` |
| `logs/` | TensorBoard training logs and `baselines.json` (Random/Greedy/Oracle results) |
| `tests/` | Unit and integration tests — environment, agents, training loop, serving layer |
| `scripts/` | CLI entry points — ONNX export, the FastAPI server, the latency benchmark, `reproduce.py`, and the figure/GIF generators |
| `notebooks/` | Results analysis and visualization (not production code) |
| `utils/` | Small shared, dependency-light helpers (currently: git commit hash lookup) |
| `docs/` | `RUNBOOK.md` — production deployment and operations guide; `media/` — generated figures |
| `.github/workflows/` | CI pipeline: lint, type-check, test with coverage gate |

## Design Decisions

See [DECISION.md](DECISION.md) for the full architectural decision log covering 22 key decisions across 9 phases.

## Documentation

- [TASK.md](TASK.md) — Phase-by-phase build plan
- [FLOW.md](FLOW.md) — Execution flow between every module
- [DECISION.md](DECISION.md) — Every architectural decision and its reasoning
- [QUIZ.md](QUIZ.md) — Knowledge verification questions for self-study
- [docs/RUNBOOK.md](docs/RUNBOOK.md) — Production deployment and operations guide
