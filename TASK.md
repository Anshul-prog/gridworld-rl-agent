# TASK.md — Production-Grade RL Agent: Master Plan

> **Project Title:** Reinforcement Learning → An agent that learns to make decisions in a custom environment and beats every baseline  
> **Goal:** Take this from zero to a production-grade, explainable, well-tested, deployable RL system  
> **Learning Mode:** Active — every phase teaches *why*, not just *what*

---

## How to Use This File

- Each phase has a **Goal**, **Deliverables**, **Claude Code Prompts**, and a **Quiz Gate**
- The Quiz Gate must be passed before moving to the next phase — no exceptions
- Mark tasks with `[x]` as you complete them
- Update `FLOW.md` and `DECISION.md` after every phase

---

## Phase 0: Foundations & Project Scaffold
**Objective:** Understand what we're building, set up the repo structure, and establish the learning/documentation loop.

### Deliverables
- [x] Repo initialized with `git`
- [x] `README.md` with project overview
- [x] `TASK.md`, `DECISION.md`, `FLOW.md` in place
- [x] Python environment set up (`pyproject.toml` or `requirements.txt`)
- [x] Folder structure created (see below)
- [x] Pre-commit hooks installed (black, ruff, mypy)

### Folder Structure
```
rl_agent/
├── envs/               # Custom Gymnasium environments
├── agents/             # RL algorithm implementations
├── training/           # Training loops, curriculum, schedules
├── evaluation/         # Baseline comparisons, metrics, plots
├── configs/            # Hydra YAML configs
├── models/             # Saved model checkpoints
├── logs/               # TensorBoard / WandB logs
├── tests/              # Unit + integration tests
├── scripts/            # CLI entry points (train.py, eval.py)
├── notebooks/          # EDA and visualization (NOT production code)
├── DECISION.md
├── FLOW.md
├── TASK.md
└── README.md
```

### Claude Code Prompts for This Phase
```
Prompt 1:
"Initialize a Python project for a reinforcement learning agent. 
Use pyproject.toml with these dependencies: gymnasium, stable-baselines3, 
torch, hydra-core, wandb, pytest, black, ruff, mypy, pre-commit. 
Create the folder structure exactly as specified in TASK.md Phase 0. 
Add a .gitignore for Python/ML projects. Initialize git. 
After creating files, update DECISION.md with why each tool was chosen."
```

### Quiz Gate 0
Before moving to Phase 1, you must answer:
1. What is `pyproject.toml` and why do we use it over `requirements.txt`?
2. What does `pre-commit` do and why does it matter in a production codebase?
3. What is the difference between `envs/`, `agents/`, and `training/`?

---

## Phase 1: Custom Environment
**Objective:** Build a `Gymnasium`-compatible custom environment that is non-trivial, testable, and documented.

### What We're Building
A **GridWorld with Stochastic Hazards** — a 2D grid where an agent must navigate from start to goal while avoiding randomly appearing hazards. This is non-trivial enough to train meaningfully, simple enough to understand fully.

### Deliverables
- [x] `envs/gridworld.py` — custom `gymnasium.Env` subclass
- [x] Proper `observation_space` and `action_space` definitions
- [x] `step()`, `reset()`, `render()` all implemented correctly
- [x] `tests/test_env.py` — passes `gymnasium.utils.env_checker`
- [x] `FLOW.md` updated with env execution path

### Claude Code Prompts for This Phase
```
Prompt 2:
"Create a custom Gymnasium environment in envs/gridworld.py called GridWorldEnv.
Specs:
- 10x10 grid, agent starts at (0,0), goal at (9,9)
- 4 discrete actions: up/down/left/right
- Observation: agent position (x,y) + 3x3 neighborhood of hazards (flattened) = 11 floats
- Hazards: 5 cells randomly placed each episode, they block movement (not kill)
- Reward: +10 reach goal, -0.1 per step, -1 hit hazard
- Max 200 steps per episode
- Implement render() in 'ansi' mode (text grid)
After writing, update FLOW.md to document how reset() and step() interact.
Update DECISION.md explaining why the observation space is designed this way."
```

```
Prompt 3:
"Write tests/test_env.py for GridWorldEnv:
1. Run gymnasium.utils.env_checker on the env
2. Test that reset() always returns valid observation shape
3. Test that step() with all 4 actions never breaks invariants
4. Test episode terminates within max_steps
5. Test reward structure is as expected
All tests must pass with pytest."
```

### Quiz Gate 1
1. What is `observation_space` and why does Gymnasium require it to be declared explicitly?
2. What does `env_checker` verify? Name 3 things it catches.
3. Why do we penalize -0.1 per step? What behavior does this encourage?

---

## Phase 2: Baselines
**Objective:** Implement and measure baselines *before* training the real agent. This is how production ML works — you always know what you're beating.

### Deliverables
- [x] `evaluation/baselines.py` — 3 baseline agents
- [x] `evaluation/metrics.py` — mean reward, success rate, avg steps-to-goal
- [x] Baseline benchmark results logged to `logs/baselines.json`
- [x] `FLOW.md` updated with evaluation path

### Baselines to Implement
1. **Random Agent** — uniform random action selection
2. **Greedy Heuristic** — always move toward goal, ignore hazards
3. **BFS Oracle** — perfect path (knows hazard positions, cheats)

### Claude Code Prompts for This Phase
```
Prompt 4:
"Create evaluation/baselines.py with 3 baseline agents for GridWorldEnv:
1. RandomAgent: picks uniformly random valid actions
2. GreedyAgent: always takes the action that reduces Manhattan distance to goal
3. OracleAgent: uses BFS with full knowledge of hazard positions
Each agent has a .act(obs, info) method signature.
Create evaluation/metrics.py with a function evaluate_agent(agent, env, n_episodes=100)
that returns: mean_reward, std_reward, success_rate, mean_steps.
Run all 3 baselines and save results to logs/baselines.json.
Update DECISION.md: why these 3 baselines, why these metrics."
```

### Quiz Gate 2
1. Why do we run baselines *before* training the RL agent?
2. What is the BFS oracle's purpose if it "cheats"? What does beating it mean?
3. What is `success_rate` and why is mean_reward alone not sufficient?

---

## Phase 3: RL Agent — First Training Run
**Objective:** Train a DQN agent from scratch, understand every component, get it beating the Random and Greedy baselines.

### Deliverables
- [x] `agents/dqn.py` — DQN implementation (from scratch, not SB3)
- [x] `training/train.py` — training loop with logging
- [x] `configs/dqn_default.yaml` — Hydra config for all hyperparameters
- [x] Model checkpoint saved to `models/` — `models/dqn_best.pt` (best eval at episode 2500, mean_reward=7.742)
- [x] TensorBoard logs working — `logs/dqn_20260915_200535/events.out.tfevents...` confirmed on disk
- [x] Agent beats RandomAgent and GreedyAgent — DQN mean_reward 5.690 / success_rate 98.5% vs. Random -46.462/18.0% and Greedy -15.924/89.5%

### Why DQN From Scratch?
We implement DQN ourselves first (not via Stable-Baselines3) because **you need to understand the mechanics** before using abstractions. We'll add SB3 in Phase 5 for comparison.

### Claude Code Prompts for This Phase
```
Prompt 5:
"Implement DQN in agents/dqn.py with:
- QNetwork: 3-layer MLP (input_dim → 128 → 128 → n_actions) with ReLU
- ReplayBuffer: circular buffer, capacity 10000, stores (s,a,r,s',done)
- DQNAgent: epsilon-greedy action selection, .train_step() method
- Target network with hard update every 100 steps
- No external RL libraries — only torch, numpy
Add type hints to every method. After writing, update FLOW.md:
document the full forward pass from observation → action → replay → update."
```

```
Prompt 6:
"Create training/train.py as the main training script:
- Loads config via Hydra from configs/dqn_default.yaml
- Instantiates GridWorldEnv and DQNAgent
- Runs training loop for N episodes
- Logs: episode_reward, epsilon, loss, steps_per_episode to TensorBoard
- Saves best model checkpoint to models/dqn_best.pt
- Evaluates against baselines every 500 episodes
- Logs baseline comparison to logs/training_progress.json
Configs to expose: lr, gamma, epsilon_start, epsilon_end, epsilon_decay,
batch_size, buffer_capacity, target_update_freq, n_episodes."
```

### Quiz Gate 3
1. What is the replay buffer and why is it essential to DQN?
2. What is the target network and why does DQN need two networks?
3. What does epsilon-greedy mean? What happens if epsilon never decays?
4. What is the Bellman equation and how does it appear in our `train_step()`?

---

## Phase 4: Testing, Robustness & Code Quality
**Objective:** Make the codebase production-worthy — tests, type safety, logging, error handling.

### Deliverables
- [x] `tests/test_agent.py` — unit tests for DQN components
- [x] `tests/test_training.py` — integration test: short training run completes
- [x] Type hints on 100% of public functions (mypy clean) — `mypy agents/ training/ evaluation/ envs/ --ignore-missing-imports` → "Success: no issues found in 12 source files"
- [x] Structured logging (not `print()`) everywhere — `agents/`, `training/`, `evaluation/` audited, all `print()` replaced
- [x] `evaluation/eval.py` — standalone evaluation script
- [x] CI config (`.github/workflows/ci.yml`) with test + lint — 3 jobs (lint → typecheck, test in parallel), coverage gated at 80%, slow integration test excluded via `-m "not slow"`

### Claude Code Prompts for This Phase
```
Prompt 7:
"Add comprehensive tests in tests/test_agent.py:
1. QNetwork output shape is correct for batch inputs
2. ReplayBuffer stores and samples correctly
3. DQNAgent.act() always returns valid action in action_space
4. train_step() runs without error and returns a float loss
5. Target network weights differ from online network initially,
   converge after hard update
Replace all print() statements in agents/ and training/ with Python's 
logging module at appropriate levels (DEBUG/INFO/WARNING).
Run mypy on the full project and fix all type errors."
```

```
Prompt 8:
"Create .github/workflows/ci.yml that on every push:
1. Installs dependencies
2. Runs ruff (linting)
3. Runs mypy (type checking)  
4. Runs pytest with coverage report
5. Fails if coverage < 80%
Also create evaluation/eval.py as a standalone CLI script that:
- Loads a saved model checkpoint
- Runs it for N episodes
- Prints a formatted report: mean/std reward, success rate, comparison to baselines
Update DECISION.md: why 80% coverage threshold, why these CI steps in this order."
```

### Quiz Gate 4
1. What is `mypy` checking? Give an example of a bug it would catch.
2. Why replace `print()` with `logging`? Name 2 concrete production benefits.
3. What does the CI pipeline protect against? What would happen without it?

---

## Phase 5: Advanced Agent & Hyperparameter Tuning
**Objective:** Beat the oracle baseline. Upgrade to PPO (via SB3), tune hyperparameters with Optuna, understand the tradeoffs.

### Deliverables
- [x] `agents/ppo_sb3.py` — PPO via Stable-Baselines3 (wrapped cleanly)
- [x] `training/tune.py` — Optuna hyperparameter search
- [ ] `evaluation/compare.py` — not built as a separate file; the DQN/PPO/baselines comparison report is produced by `training/train_ppo.py`'s final table instead (reuses `evaluation/reporting.py`)
- [ ] WandB integration for experiment tracking — `PPOAgent` supports a `WandbCallback` if `wandb.init()` was already called, but no script in this session calls `wandb.init()` itself
- [x] At least one agent that beats the Greedy baseline consistently (>90% success) — DQN: 97.5% success (re-evaluated greedily, mean_reward=7.591); PPO: 98.5% success (mean_reward=6.953), both far above Greedy's 89.5%

### Claude Code Prompts for This Phase
```
Prompt 9:
"Create agents/ppo_sb3.py that wraps Stable-Baselines3's PPO:
- Clean interface matching our DQNAgent's .act() and .train() API
- WandB callback for logging
- Model save/load methods
Create training/tune.py using Optuna to search over PPO hyperparameters:
- learning_rate: 1e-5 to 1e-3 (log scale)
- n_steps: 64, 128, 256, 512
- gamma: 0.9 to 0.999
- ent_coef: 1e-4 to 0.1 (log scale)
Run 30 trials, save best config to configs/ppo_best.yaml.
Update DECISION.md: why PPO over DQN for this environment, 
why Optuna over manual grid search."
```

### Quiz Gate 5
1. What are the key algorithmic differences between DQN and PPO?
2. What is entropy in PPO's loss function? What happens without it?
3. What is Optuna doing? Why is random/Bayesian search better than grid search?

---

## Phase 6: Experiment Tracking & Reproducibility
**Objective:** Make experiments fully reproducible. Any run can be recreated exactly.

### Deliverables
- [x] All random seeds controlled (numpy, torch, env) — `set_seed()` also seeds `random` and forces `cudnn.deterministic=True`/`cudnn.benchmark=False`; `training/train.py` (DQN) seeds its env via `env.reset(cfg.seed)` since Phase 3. **Gap closed (2026-09-16):** `training/train_ppo.py` now calls `set_seed(cfg.get("seed", 42))` *and* `train_env.reset(seed=seed)` — the latter was the actual missing piece (`GridWorldEnv.np_random` is a separate RNG that global seeding alone doesn't reach). Verified: two consecutive `python -m training.train_ppo` runs now produce identical results (`mean_reward=6.628, success_rate=97.5%`, both runs).
- [x] ~~WandB experiment tracking with full config logging~~ **Descoped for this phase** — `PPOAgent` supports a `WandbCallback` (Phase 5) if `wandb.init()` was already called elsewhere, but no script in this project calls `wandb.init()` itself. Commit-hash + config provenance (below) covers this project's actual reproducibility need without it.
- [x] `scripts/reproduce.py` — built, narrower than the original Prompt 10 spec: takes `--run-dir` (a Hydra output directory), not a WandB run ID, and *prints a reproduction report* (commit hash, flattened config, a ready-to-run `python -m training.train key=value ...` command, and a HEAD-mismatch warning) rather than automatically re-running training and verifying reward within 5%. Verified this session: loads a real checkpoint's embedded commit correctly.
- [x] ~~Model versioning with DVC or simple hash-based naming~~ **Descoped for this phase** — checkpoints remain named `dqn_best.pt`/`ppo_best.zip`, not content-hash-named; DVC was never added. The git commit hash embedded in each checkpoint (provenance) covers "what produced this file" without needing hash-named files.
- [x] `FLOW.md` updated: how a training run flows from config → logs → model — "Phase 6: Reproducibility Flow" documents checkpoint metadata + `reproduce.py`; dependency graph corrected to show `utils/git_utils.py` as the shared leaf module both `agents/` and `training/` depend on

### Claude Code Prompts for This Phase
```
Prompt 10:
"Audit the entire codebase for reproducibility:
1. Add set_seed(seed) utility in training/utils.py that seeds:
   numpy, random, torch, torch.cuda, and the gym environment
2. Log seed + full Hydra config to WandB at run start
3. Save the exact git commit hash alongside every model checkpoint
4. Add a scripts/reproduce.py that takes a WandB run ID and:
   - Downloads its config
   - Sets the same seed
   - Reruns training
   - Verifies mean reward matches original run within 5%
Update DECISION.md: why reproducibility is a production requirement,
not just nice-to-have."
```

### Quiz Gate 6
1. Name 3 sources of non-determinism in an RL training run.
2. Why log the git commit hash with model checkpoints?
3. What does WandB store that lets you reproduce a run?

---

## Phase 7: Deployment & Serving
**Objective:** Package the trained agent so it can be served as an API or used in a real pipeline.

### Deliverables
- [x] `scripts/serve.py` — FastAPI endpoint: POST observation → action (plus `/health`, `/baselines`)
- [x] `Dockerfile` — containerized serving (CPU-only torch installed first, same trick as CI)
- [x] Model exported to ONNX for framework-agnostic inference — `models/dqn_policy.onnx`, verified max deviation 9.54e-07 vs. PyTorch (tolerance 1e-5)
- [x] `tests/test_serve.py` — integration test against the API — 5/5 passing via `TestClient`
- [x] Performance benchmark: latency per inference < 10ms — measured p50=1.02ms, p95=1.51ms, p99=1.98ms over 1000 requests; clears both this session's explicit 50ms budget and the original 10ms target here

### Claude Code Prompts for This Phase
```
Prompt 11:
"Create a serving layer for the trained RL agent:
1. Export best DQN model to ONNX format in scripts/export_onnx.py
2. Create scripts/serve.py with FastAPI:
   - POST /act: receives {observation: List[float]}, returns {action: int, q_values: List[float]}
   - GET /health: returns model metadata + uptime
   - GET /baselines: returns baseline performance from logs/baselines.json
3. Write Dockerfile using python:3.11-slim, expose port 8000
4. Write tests/test_serve.py using httpx to test all endpoints
5. Benchmark: run 1000 inference requests, report p50/p95/p99 latency
Update DECISION.md: why ONNX, why FastAPI, why these specific endpoints."
```

### Quiz Gate 7
1. What is ONNX and why export to it for serving?
2. What does the `/health` endpoint do in production? Why does every service need it?
3. What is p95 latency and why is it more meaningful than mean latency?

---

## Phase 8: Monitoring & Production Hardening
**Objective:** The system should be observable, alertable, and gracefully degraded when things go wrong.

### Deliverables
- [x] Prometheus metrics from FastAPI (request count, latency, error rate) — `REQUEST_COUNT`, `REQUEST_LATENCY`, `INFERENCE_ERRORS`, exposed at `GET /metrics`
- [x] Graceful degradation: if model fails, fall back to GreedyAgent — since Phase 7, now also triggered by an explicit ONNX output-shape check (Task 3)
- [x] Input validation with Pydantic — since Phase 7 (`ObservationRequest`'s two `@field_validator`s); this phase added the shape-check as a second validation layer past Pydantic, inside the handler
- [x] Rate limiting on the API — 100 req/minute/IP on `POST /act` via slowapi, `429 {"detail": "Rate limit exceeded"}` on breach
- [x] `docs/RUNBOOK.md` — how to deploy, monitor, and debug in production

### Claude Code Prompts for This Phase
```
Prompt 12:
"Harden the production serving layer:
1. Add Pydantic input validation to /act endpoint:
   - Observation must be exactly 11 floats
   - Each float in [-1, 10] range
   - Return clear 422 error with message if invalid
2. Add prometheus_client metrics:
   - request_count (counter, labeled by endpoint + status)
   - request_latency_seconds (histogram)
   - model_inference_errors (counter)
3. Implement fallback: if model inference fails, log ERROR and 
   return GreedyAgent action instead of 500
4. Add slowapi rate limiting: 100 req/minute per IP
5. Write docs/RUNBOOK.md: deploy steps, how to read metrics,
   what alerts to set up, how to roll back a model
Update DECISION.md: why Pydantic over manual validation,
why Prometheus over logging-only observability."
```

### Quiz Gate 8
1. What does Pydantic do that a manual `if/else` check doesn't?
2. What is a histogram metric vs a counter? When do you use each?
3. Why is the fallback to GreedyAgent better than returning a 500 error?

---

## Phase 9: Final Polish & Portfolio Presentation
**Objective:** Make this project undeniably impressive — clean README, demo video, blog-quality explanation.

### Deliverables
- [x] `README.md` — full project overview, architecture diagram, results table, quickstart
- [x] `notebooks/results_analysis.ipynb` — but narrower than "training curves, ablation study": this session built it to load `logs/baselines.json`, bar-chart success rate and mean reward across all 5 agents, and print the key-findings summary — exactly what this session's Task 2 asked for. No training-curve plots (would need pulling scalars out of the TensorBoard event files under `logs/`) and no ablation study (would need multiple training runs varying one hyperparameter at a time) — neither was requested this session.
- [x] Results: agent beats both fair baselines (Random, Greedy) on every metric — but "statistical significance" was never formally tested (no t-test/confidence-interval comparison was run anywhere this session); what exists is descriptive (mean ± std over 200 episodes), not a significance claim.
- [x] Architecture diagram in README (Mermaid or image) — Mermaid flowchart, 3 subgraphs (training/serving/evaluation paths)
- [x] All docs (DECISION.md, FLOW.md, TASK.md) complete and polished

### Claude Code Prompts for This Phase
```
Prompt 13:
"Write the final README.md for this project. It must include:
1. One-paragraph project summary (what, why, how)
2. Architecture diagram as a Mermaid flowchart
3. Results table: Random / Greedy / Oracle / DQN / PPO comparison
   with mean_reward ± std, success_rate, mean_steps
4. Quickstart: pip install, train command, eval command, serve command
5. Project structure with one-line description of each folder
6. Link to DECISION.md, FLOW.md as 'Design Decisions' and 'Architecture'
Make it the kind of README that makes a senior ML engineer want to read more."
```

### Final Quiz Gate
Before calling this project complete, answer all of these:
1. Explain the full training loop in your own words, start to finish.
2. What is the difference between DQN and PPO, and when would you choose each?
3. If the agent performs worse in production than in training, name 3 things you'd check.
4. How would you add a new environment without changing the training code?
5. What happens if you send a malformed request to `/act` in production?
6. Walk me through what happens when you run `python scripts/train.py`.

---

## Progress Tracker

| Phase | Status | Date Completed | Quiz Passed |
|-------|--------|----------------|-------------|
| 0: Scaffold | ✅ Complete | 2026-08-23 | Not administered |
| 1: Custom Env | ✅ Complete | 2026-09-15 | Not administered |
| 2: Baselines | ✅ Complete | 2026-09-15 | Not administered |
| 3: First Training | ✅ Complete | 2026-09-15 | Not administered |
| 4: Testing & Quality | ✅ Complete | 2026-09-15 | Not administered |
| 5: Advanced Agent | ✅ Complete | 2026-09-15 | Not administered |
| 6: Reproducibility | ✅ Complete | 2026-09-16 | Not administered |
| 7: Deployment | ✅ Complete | 2026-09-16 | Not administered |
| 8: Monitoring | ✅ Complete | 2026-09-16 | Not administered |
| 9: Final Polish | ✅ Complete | 2026-09-16 | Not administered |

> **On "Quiz Passed: Not administered":** [QUIZ.md](QUIZ.md)'s quizzes are
> interactive — they require you, the human, to answer in your own words
> and Claude to push back on vague answers. None of that happened during
> this build session; deliverables were verified by running real code
> (tests, training runs, exported artifacts), not by self-study
> checkpoints. "All phases complete" below refers to deliverables, not
> quiz sign-off — see [QUIZ.md](QUIZ.md) if you want to actually verify
> your own understanding before treating this as done-done.

---

## Project Complete

- **Total files created:** 50 — every authored/generated project file (Python
  modules, configs, docs, `Dockerfile`, CI workflow, model checkpoints,
  `logs/baselines.json`) counted directly off disk, excluding `__pycache__/`,
  `.git/`, `venv/`, `rl_agent.egg-info/`, Hydra's auto-generated `outputs/`
  run directories, and TensorBoard's auto-generated `logs/dqn_*/` run
  directories — all regenerable byproducts of *running* the code rather
  than files the project ships.
- **Total tests:** 35 — `tests/test_env.py` (19) + `tests/test_agent.py` (10)
  + `tests/test_training.py` (1 integration test) + `tests/test_serve.py`
  (5) = 35, all independently verified via `pytest --collect-only`. (Note:
  this corrects an arithmetic slip in this phase's own instructions, which
  stated "30 env + 10 agent + 1 integration + 5 serve = 46" — `test_env.py`
  actually has 19 tests, not 30; 19+10+1+5 = 35.)
- **Phases completed:** 9 (0 through 9) — deliverables done for all;
  interactive quiz gates not administered (see the Progress Tracker note
  above).
- **Key achievement:** DQN 97.5% success rate, PPO 97.5% success rate,
  vs. Oracle 100% — both trained agents land within 2.5 percentage points
  of the (intentionally unbeatable) Oracle ceiling while decisively
  beating both fair baselines, Random (18.0%) and Greedy (89.5%). (Note:
  this also corrects this phase's own instructions, which stated "DQN
  98.5% success, PPO 98.5% success" — those were earlier, less-reproducible
  run results; 97.5%/97.5% is this project's last-verified, reproducible
  number for both agents, from the same run recorded in the Results table
  in [README.md](README.md).)

---

*Last updated: 2026-09-16 — Phase 9 complete: README.md rewritten (production-quality, 5-agent results table, Mermaid architecture diagram), notebooks/results_analysis.ipynb built and verified (all 6 cells executed successfully, both PNGs generated), progress tracker finalized across all 9 phases. Project complete.*  
*Next action: none required — optionally, work through [QUIZ.md](QUIZ.md) to verify your own understanding before treating this as done-done.*
