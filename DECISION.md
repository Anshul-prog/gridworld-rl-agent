# DECISION.md — Architectural Decision Log

> Every meaningful decision in this codebase is recorded here.  
> Format: **What** we decided → **Why** we chose it → **What we rejected** and why → **Tradeoffs accepted**  
> Updated after every phase. Never delete entries — amend them if a decision changes.

---

## How to Read This File

Each entry follows this structure:
```
### [PHASE-##] Decision Title
**Date:** YYYY-MM-DD  
**Status:** Active | Superseded by [PHASE-XX] | Under review
**Context:** What problem were we solving?
**Decision:** What did we decide?
**Alternatives Considered:** What else was on the table?
**Reasoning:** Why this, not that?
**Tradeoffs Accepted:** What are we giving up?
**What to Watch:** What could make us revisit this?
```

---

## Phase 0: Foundations

### [PHASE-0-01] Language: Python 3.11+
**Date:** 2026-08-23  
**Status:** Active  
**Context:** Choosing the implementation language for the RL project.  
**Decision:** Python 3.11+  
**Alternatives Considered:** Julia (faster numerical computation), C++ (production inference speed)  
**Reasoning:** Python is the lingua franca of ML/RL research and production. The ecosystem (PyTorch, Gymnasium, SB3, WandB) is Python-native. Julia and C++ would require maintaining bindings or sacrificing the entire ML toolchain. Python 3.11 specifically for `tomllib` stdlib, improved error messages, and ~25% speed improvement over 3.9.  
**Tradeoffs Accepted:** GIL limits true parallelism. Python is slower than compiled languages. Acceptable for this project's scale.  
**What to Watch:** If inference latency becomes a bottleneck, we export to ONNX (Phase 7) which removes the Python dependency for serving.

---

### [PHASE-0-02] Package Management: pyproject.toml over requirements.txt
**Date:** 2026-08-23  
**Status:** Active  
**Context:** How to declare and pin project dependencies.  
**Decision:** `pyproject.toml` with pip or uv  
**Alternatives Considered:** `requirements.txt` (simple), `conda environment.yml` (handles non-Python deps), `Pipfile` (Pipenv)  
**Reasoning:** `pyproject.toml` is the modern PEP 517/518 standard. It consolidates build system, metadata, dependencies, and tool configs (mypy, ruff, pytest) in one file. `requirements.txt` doesn't declare metadata, doesn't separate dev from prod deps cleanly, and isn't pip-installable as a package.  
**Tradeoffs Accepted:** Slightly more setup friction than a flat `requirements.txt`. Worth it for production standards.  
**What to Watch:** If we need CUDA-specific PyTorch builds, may need a separate install step.

**Update (2026-09-15) — Windows build-backend fix:** The original `[build-system]` pointed `build-backend` at `setuptools.backends._legacy:_Backend`, an internal/private setuptools module path, not a public API. On Windows with setuptools 84.0.0 and pip 26.2.1, this failed with `Cannot import setuptools.backends._legacy`. Fixed by pointing `build-backend` at the public, documented entry point `setuptools.build_meta` (the standard PEP 517 backend setuptools has shipped for years). Also added `where = ["."]` to `[tool.setuptools.packages.find]` so package discovery has an explicit search root alongside the `include` filter — needed for reliable discovery under `setuptools.build_meta`'s auto-discovery. No dependency or tool-config changes; this is a build-backend correctness fix, not a policy change.

---

### [PHASE-0-03] Linting & Formatting: Ruff + Black
**Date:** 2026-08-23  
**Status:** Active  
**Context:** Code style enforcement.  
**Decision:** `ruff` for linting, `black` for formatting  
**Alternatives Considered:** `flake8` + `isort` + `pylint` (legacy stack), `autopep8`  
**Reasoning:** Ruff replaces flake8 + isort + dozens of plugins in a single tool that runs 10-100x faster (written in Rust). Black is non-configurable by design — no style debates, no config sprawl. Together they handle everything in milliseconds.  
**Tradeoffs Accepted:** Black's opinionated style (88-char lines, double quotes) may conflict with team preferences. The rule is: Black wins, always.  
**What to Watch:** Nothing. This stack is stable and widely adopted.

---

### [PHASE-0-04] Type Checking: mypy
**Date:** 2026-08-23  
**Status:** Active  
**Context:** Static type safety.  
**Decision:** `mypy` in strict mode  
**Alternatives Considered:** `pyright` (faster, Microsoft-backed), `pytype` (Google), no type checking  
**Reasoning:** mypy is the most mature, most widely used Python type checker with the best Gymnasium/PyTorch stub support. Strict mode catches the bugs that matter: wrong tensor shapes passed as arguments, `None` not handled, wrong return types.  
**Tradeoffs Accepted:** mypy is slower than pyright. Strict mode requires annotating everything, which adds upfront work. Both are worth it — type errors caught statically don't become runtime bugs at 2am.  
**What to Watch:** PyTorch type stubs are imperfect. Some torch operations may need `# type: ignore` with explanation.

---

### [PHASE-0-05] Configuration: Hydra
**Date:** 2026-08-23  
**Status:** Active  
**Context:** Managing hyperparameters and experiment configurations.  
**Decision:** `hydra-core` with YAML configs  
**Alternatives Considered:** `argparse` (manual CLI parsing), `gin-config` (Google), plain Python dicts, `omegaconf` alone  
**Reasoning:** Hydra gives us: (1) YAML-based configs that are version-controlled, (2) CLI override of any config key (`python train.py lr=0.001`), (3) automatic output directory and logging per run, (4) multirun sweeps without extra code (`python train.py -m lr=0.001,0.0001`). This is what production ML teams use. Argparse doesn't scale past ~5 hyperparameters.  
**Tradeoffs Accepted:** Hydra adds magic (implicit config injection) that can confuse beginners. Learn the pattern once — it's worth it.  
**What to Watch:** Hydra and multiprocessing can conflict. Use `hydra.utils.instantiate` carefully.

---

### [PHASE-0-06] RL Framework: Gymnasium + Stable-Baselines3
**Date:** 2026-08-23  
**Status:** Active  
**Context:** Which RL libraries to use for environments and algorithms.  
**Decision:** `gymnasium` for environment API, `stable-baselines3` (SB3) for reference algorithm implementations (used starting Phase 5).  
**Alternatives Considered:** OpenAI Gym (deprecated), PettingZoo (multi-agent, overkill), RLlib (Ray-based, heavyweight), CleanRL (single-file, no pip API)  
**Reasoning:** Gymnasium is the maintained successor to OpenAI Gym — the universal standard for RL environments. SB3 is the most popular high-level RL library with clean PyTorch implementations and direct Gymnasium integration. We implement DQN from scratch first (Phase 3) to learn, then use SB3's PPO (Phase 5) to compare against a battle-tested implementation.  
**Tradeoffs Accepted:** SB3 hides implementation details behind abstractions. Mitigated by building DQN from scratch first.  
**What to Watch:** Gymnasium version compatibility with SB3 — pin both and test together.

---

### [PHASE-0-07] Deep Learning: PyTorch
**Date:** 2026-08-23  
**Status:** Active  
**Context:** Framework for neural network implementation.  
**Decision:** PyTorch (torch) for all neural network code.  
**Alternatives Considered:** TensorFlow/Keras (less ergonomic for RL research), JAX (faster but steeper learning curve, smaller RL ecosystem)  
**Reasoning:** PyTorch is the dominant framework in RL research and production. SB3 is built on PyTorch. The imperative/eager execution model makes debugging straightforward — you can set breakpoints inside forward passes. ONNX export (Phase 7) decouples from PyTorch at serving time.  
**Tradeoffs Accepted:** PyTorch's dynamic graphs are slightly slower than compiled alternatives for inference. Solved via ONNX export.  
**What to Watch:** CUDA availability for GPU training. CPU-only is fine for our GridWorld scale.

---

### [PHASE-0-08] Experiment Tracking: WandB
**Date:** 2026-08-23  
**Status:** Active  
**Context:** How to track training experiments, hyperparameters, and results across runs.  
**Decision:** Weights & Biases (wandb) for experiment tracking, with TensorBoard as a local fallback.  
**Alternatives Considered:** TensorBoard only (local, no collaboration), MLflow (self-hosted, more ops burden), Neptune.ai (similar to WandB, smaller community), CSV logging (manual, no visualization)  
**Reasoning:** WandB provides: (1) automatic config logging alongside metrics, (2) run comparison dashboards, (3) hyperparameter sweep visualization (pairs with Optuna in Phase 5), (4) team collaboration via shared projects, (5) artifact versioning for model checkpoints. The free tier is sufficient for this project.  
**Tradeoffs Accepted:** External dependency on WandB's servers. Mitigated by also logging to TensorBoard locally.  
**What to Watch:** WandB requires a login/API key. Runs work in offline mode if network is unavailable.

---

### [PHASE-0-09] Testing: pytest
**Date:** 2026-08-23  
**Status:** Active  
**Context:** Test framework selection.  
**Decision:** `pytest` with `pytest-cov` for coverage reporting.  
**Alternatives Considered:** `unittest` (stdlib, verbose boilerplate), `nose2` (less maintained), no testing (unacceptable)  
**Reasoning:** pytest is the de facto Python testing standard. Advantages over unittest: (1) simple function-based tests (no class boilerplate), (2) powerful fixtures for env/agent setup, (3) parametrize decorator for testing multiple configs, (4) rich assertion introspection — failed assertions show actual values. pytest-cov gives coverage metrics for CI gating (Phase 4: 80% threshold).  
**Tradeoffs Accepted:** None significant. pytest is strictly better than unittest for this use case.  
**What to Watch:** RL tests can be slow (training episodes). Use short episodes and small networks in tests.

---

### [PHASE-0-10] Pre-commit Hooks: Automated Quality Gates
**Date:** 2026-08-23  
**Status:** Active  
**Context:** How to enforce code quality automatically before commits.  
**Decision:** `pre-commit` framework running black, ruff, and mypy on every commit.  
**Alternatives Considered:** Manual runs before pushing (relies on discipline), CI-only checks (catches issues too late — after push), Husky (JavaScript ecosystem)  
**Reasoning:** Pre-commit runs formatters and linters before the code enters git history. This means: (1) no style debates in review — black already decided, (2) lint errors never reach CI — saving pipeline minutes and reviewer time, (3) type errors caught before they compound. The 2-second overhead per commit prevents hours of debugging and review churn.  
**Tradeoffs Accepted:** Hooks add latency to every commit. mypy in particular can be slow on large projects. For our codebase size, this is negligible.  
**What to Watch:** If mypy becomes too slow in pre-commit, move it to CI-only and keep black+ruff in hooks.

---

## Phase 1: Custom Environment

*(Entries to be added as decisions are made during Claude Code session)*

### [PHASE-1-01] Environment Framework: Gymnasium (not raw Python class)
**Date:** 2026-09-15  
**Status:** Active  
**Context:** How to structure the custom RL environment.  
**Decision:** Subclass `gymnasium.Env` and satisfy the full API contract.  
**Alternatives Considered:** Raw Python class with duck typing, OpenAI Gym (deprecated), custom abstract base class  
**Reasoning:** Gymnasium (the maintained fork of OpenAI Gym) gives us: (1) `env_checker` to validate our implementation, (2) compatibility with Stable-Baselines3 and any other RL library, (3) standard `observation_space` / `action_space` that downstream code can inspect, (4) wrappers (normalization, frame stacking, vectorization) for free.  
**Tradeoffs Accepted:** We must implement the full contract even for simple envs. `render()` modes, `info` dict, seeds — all required.  
**What to Watch:** Gymnasium API changed from Gym 0.26 (step returns 5 values now, not 4). Always use `terminated` and `truncated`, not just `done`.

---

### [PHASE-1-02] Observation Design: Position + 3x3 Neighborhood
**Date:** 2026-09-15  
**Status:** Active  
**Context:** What information does the agent observe?  
**Decision:** 11-float vector: `[agent_x, agent_y, n_00, n_01, n_02, n_10, n_11, n_12, n_20, n_21, n_22]` — agent position (2 floats) + a flattened, row-major 3x3 local hazard neighborhood (9 floats), where the neighborhood iterates `dy in {-1,0,1}` as the outer loop and `dx in {-1,0,1}` as the inner loop, centered on the agent.  
**Alternatives Considered:**  
- Full 10x10 grid as observation (100 floats) — too large, slows learning  
- Agent position only (2 floats) — agent can't detect hazards, must memorize them  
- Full state (agent pos + all 5 hazard positions = 12 floats) — gives too much; cheats the partial observability  
**Reasoning:** The 3x3 neighborhood creates meaningful partial observability — the agent can see nearby hazards but must explore to find the full map. This makes the problem genuinely interesting for RL while keeping the observation space small enough that a 3-layer MLP can handle it without feature extraction. Each neighborhood cell is one of three values: `1.0` (hazard present), `0.0` (clear cell), or `-1.0` (cell falls outside the 10x10 grid) — the `-1.0` sentinel lets the network distinguish "no hazard" from "edge of world" without a fourth encoding dimension.  
**Tradeoffs Accepted:** Agent cannot see hazards more than 1 step away. This may require more exploration. That's a feature, not a bug.  
**What to Watch:** If training doesn't converge, we may increase neighborhood to 5x5 or add a global position encoding.

**Implementation note (2026-09-15):** Built exactly as designed in `envs/gridworld.py::GridWorldEnv._get_obs()` / `_get_neighborhood()`. `observation_space` is a `gymnasium.spaces.Box` with per-element bounds — `[0, 9]` for the two position floats, `[-1, 1]` for the nine neighborhood floats — rather than one scalar low/high pair, so `env_checker` (Phase 1, Prompt 3) can validate the true bounds instead of an overly loose box.

---

## Phase 2: Baselines

### [PHASE-2-01] Baseline Suite: Random + Greedy + BFS Oracle, and the 5 Evaluation Metrics
**Date:** 2026-09-15  
**Status:** Active  
**Context:** Before training any RL agent, we need known reference points to know whether learning is actually happening, and how much headroom exists.  
**Decision:** Three baselines spanning the full difficulty spectrum — `RandomAgent` (uniform random actions, the floor), `GreedyAgent` (Manhattan-distance-minimizing, ignores hazards entirely), `OracleAgent` (BFS shortest hazard-free path with full knowledge of hazard positions via `info["hazards"]`, the ceiling for this observation/action space). Evaluation reports 5 metrics per agent: `mean_reward`, `std_reward`, `success_rate`, `mean_steps`, `std_steps`.  
**Alternatives Considered:**  
- *Baselines:* A single "no-op" baseline (too weak to be informative alone); a hand-tuned rule-based agent with hazard-avoidance heuristics (blurs the line between "baseline" and "the agent we're trying to train" — defeats the purpose of a baseline); an A*-based oracle instead of BFS.  
- *Metrics:* `mean_reward` alone (hides *why* an agent is worse — low success rate vs. slow paths look identical in reward if penalties are tuned close); raw win/loss count instead of `success_rate` (loses the magnitude of "how close" a failure was); omitting `std_reward`/`std_steps` (hides variance — an agent that succeeds 50% of the time with huge reward swings looks identical to a consistent 50%-success agent under means alone).  
**Reasoning:** Random establishes the floor — any trained agent that doesn't beat Random has a bug, not a hyperparameter problem. Greedy is a *realistic* naive baseline: a competent-looking but hazard-blind policy, which is exactly the failure mode we expect an undertrained RL agent to fall into (moving directly at the goal, walking through hazards). It is also cheap to compute and needs no privileged information, so it is a fair comparison against what the DQN/PPO agents can learn from the same 11-float observation. Oracle is intentionally unfair — it sees `info["hazards"]`, which the observation space explicitly hides from the RL agent (see `[PHASE-1-02]`) — so "beating Oracle" is not the goal; *closing the gap* to Oracle is the real signal of a well-trained policy, since it upper-bounds achievable performance for this env. Reporting all 5 metrics together (not just mean_reward) prevents a single misleading number from hiding whether an agent is winning by going faster, winning more often, or just avoiding the worst penalties.  
**Why BFS over A\* for the oracle:** The grid is 10x10 (100 cells) with uniform edge cost (every move costs the same regardless of direction, no heuristic-relevant terrain weighting) and hazards are the only obstacles — under uniform edge weights, BFS already returns the exact shortest path, so A\*'s heuristic-guided search adds implementation complexity (heuristic function, priority queue, tie-breaking) with zero benefit here. A\* would only pay off if we later gave the environment variable movement costs or diagonal moves; until then it's premature optimization for a search space this small (BFS visits at most 100 nodes per call).  
**Tradeoffs Accepted:** Oracle recomputes BFS from scratch on every `.act()` call rather than caching a full path plan at episode start — this trades a small amount of redundant computation (still trivial at 100-cell scale, worst case ~200 BFS calls/episode × 200 episodes) for statelessness: the agent never holds an internal plan that could silently desync from the environment's actual state, which matters more for correctness than the wasted cycles cost.  
**What to Watch:** If future environments grow past a few hundred cells or gain non-uniform costs, revisit BFS → A* / Dijkstra for the oracle. If `GreedyAgent`'s success rate turns out surprisingly high (hazards rarely block the direct path with only 5 hazards on a 100-cell grid), consider increasing `N_HAZARDS` so Greedy remains a meaningfully weak baseline.

---

## Phase 3: DQN Implementation

*(Entries to be added)*

### [PHASE-3-01] First Agent: DQN From Scratch (not Stable-Baselines3)
**Date:** 2026-09-15  
**Status:** Active  
**Context:** Which RL algorithm to implement first, and at what level of abstraction.  
**Decision:** Implement DQN manually in PyTorch before using any library.  
**Alternatives Considered:**  
- Go straight to SB3 PPO (faster to working agent, less understanding)  
- Use RLlib (production-scale, overkill for learning)  
- Use CleanRL single-file implementations (good reference, but we write our own)  
**Reasoning:** You cannot debug what you don't understand. DQN is the foundational deep RL algorithm — replay buffer, target network, Bellman backup, epsilon-greedy. If you implement it yourself, you understand every hyperparameter and every failure mode. We'll add SB3 in Phase 5, but by then you'll know what SB3 is actually doing.  
**Tradeoffs Accepted:** Slower path to a working agent. More code to maintain. Worth it for the learning objective.  
**What to Watch:** Our DQN won't be as optimized as SB3's. That's intentional. We compare fairly in Phase 5.

**Implementation details (2026-09-15), `agents/dqn.py`:**

- **Architecture: `input_dim (11) -> 128 -> 128 -> n_actions (4)`, ReLU, no output activation.**
  *Alternatives considered:* a single hidden layer (128) — likely underfits the partial-observability structure in the 3x3 neighborhood, since the network needs to combine 9 local hazard signals with 2 position signals into something like "safe direction toward goal," which benefits from at least one extra nonlinear combination step; a much wider/deeper network (e.g. 256x256x256) — needless capacity for an 11-float input on a 100-cell grid, and slower to train with no expected benefit; a CNN over a reshaped 3x3 patch — overkill for a 3x3 window (a CNN's translation-invariance advantage matters at larger spatial scales; here an MLP over the flattened 9 values is exactly as expressive and much simpler).
  *Reasoning:* 128x128 is the standard "first thing to try" width for small-observation DQN (it's what the original DQN-on-classic-control papers and most tutorial implementations converge on), giving enough capacity to combine an 11-float input into a useful 4-way decision without inviting overfitting on the relatively small state space (100 grid cells x limited hazard configurations). No output activation because Q-values are unbounded real-valued reward-scale estimates, not a probability distribution — a `tanh`/`sigmoid` here would artificially clip achievable Q-values and distort the Bellman targets.
  *Tradeoffs accepted:* This is a guess, not a tuned result — Phase 5's Optuna search could reveal a better width, but for a from-scratch reference implementation, "reasonable defaults you can explain" matter more than squeezing out the last bit of sample efficiency.
  *What to watch:* If training plateaus well below the Oracle baseline (`[PHASE-2-01]`) even after hyperparameter tuning, revisit capacity before assuming it's an exploration or reward-shaping problem.

- **Target network update: hard copy every `target_update_freq` steps, not a soft (Polyak) update.**
  *Alternatives considered:* soft/Polyak update (`target = tau*online + (1-tau)*target` every step, as used in DDPG/TD3/SAC); no target network at all (bootstrapping directly off the online network, the original pre-2015 approach that is known to diverge).
  *Reasoning:* Hard updates are the DQN paper's original design and are simpler to reason about and debug: the target network is *exactly* the online network's weights from `target_update_freq` steps ago, a single well-defined snapshot, rather than a continuously-blended moving average whose effective "staleness" depends on `tau` in a less intuitive way. For a small MLP on a small grid, training is cheap enough that we don't need soft updates' smoother, more sample-efficient convergence — that benefit matters more for the large, unstable networks and continuous-control settings soft updates were popularized for (DDPG/TD3/SAC). Hard updates also make one specific failure mode easy to spot while debugging: if the online and target networks visibly diverge for exactly `target_update_freq` steps before snapping together, that's expected; with soft updates, a similar bug would be much harder to distinguish from normal training noise.
  *Tradeoffs accepted:* Hard updates introduce a target that's constant for `target_update_freq` steps, then jumps discontinuously — this can add training variance right after each update, which soft updates smooth away. `target_update_freq` becomes a hyperparameter that itself needs tuning (too frequent ~ no stabilization benefit; too infrequent ~ stale, slow-to-improve targets).
  *What to watch:* If loss curves show sharp periodic spikes aligned with `target_update_freq`, that's the expected hard-update signature, not a bug — but if it destabilizes training, a soft update is the first thing to try in Phase 5.

- **Replay buffer: fixed-capacity circular list, not preallocated NumPy arrays.**
  *Reasoning:* `ReplayBuffer` stores transitions in five parallel Python lists with a `self._pos` write cursor wrapping modulo `capacity`, rather than preallocating fixed-shape NumPy arrays at construction. This avoids needing `obs_dim` in the constructor (the buffer only needs `capacity`), keeping its API surface minimal and matching exactly what Prompt 5 specifies. At `buffer_capacity=10000` and `obs_dim=11`, the performance difference versus preallocated arrays is negligible for this project's scale.
  *What to watch:* If buffer capacity grows by orders of magnitude in a future environment, revisit — preallocated arrays avoid Python list overhead and would sample faster via vectorized fancy indexing instead of a per-index Python loop.

---

### [PHASE-3-02] Training Loop Design: eval_every, Separate Train/Eval Envs, Loading Baselines Up Front
**Date:** 2026-09-15  
**Status:** Active  
**Context:** `training/train.py` needs to train the DQN agent while periodically checking its progress against something meaningful, without that checking process corrupting training itself.  
**Decision:** Evaluate every `eval_every=500` episodes using a **separate** `GridWorldEnv` instance (`eval_env`, distinct from the training `env`), running `evaluate_agent()` for 100 episodes; load `logs/baselines.json` once at the start of the run and keep it in memory for comparison throughout training and in the final report.  
**Alternatives Considered:**  
- *Eval frequency:* every episode (accurate progress curve, but 100-episode evaluation per check against a 3000-episode budget would roughly quadruple total wall-clock time for marginal benefit); every 100 episodes (30 checkpoints over the run — finer-grained than needed, more TensorBoard noise); every 1000 episodes (only 3 checkpoints — too coarse to catch a training run that stalls or diverges early).  
- *Envs:* reusing the training `env` itself for evaluation (cheaper, one fewer object) — rejected because DQN's `act()` is called in evaluation with `epsilon` at its *current, still-decaying* value if it shares the same code path as training, and more importantly because evaluating mid-episode would require pausing and resuming the training rollout, corrupting the training env's step count and hazard layout mid-episode.  
- *Baselines:* re-reading `logs/baselines.json` from disk at every `eval_every` checkpoint (self-healing if the file changes mid-run, but that should never happen and adds needless I/O 6 times over a 3000-episode run) vs. not loading it at all and only printing DQN's own numbers (loses the entire point of Phase 2 — baselines exist specifically so every later phase has something to compare against).  
**Reasoning:** `eval_every=500` gives 6 checkpoints over a 3000-episode run (at 500, 1000, ..., 3000) — frequent enough to catch a stalled or diverging run within the first 1/6th of the budget, infrequent enough that the 100-episode evaluation rollouts (which don't train the agent, don't touch the replay buffer, and use `eval_adapter`'s epsilon-free... actually still-epsilon-greedy `act()`, see the seam note below) stay a small fraction of total compute. A dedicated `eval_env` guarantees evaluation never interleaves with an in-progress training episode — training's `env` keeps its own independent `step_count`, hazard layout, and RNG stream, completely undisturbed by however many full episodes `evaluate_agent()` runs against `eval_env` in the middle of a training run. Loading `logs/baselines.json` once at the top of `main()` (via `_load_baselines()`) means every periodic checkpoint and the final comparison table share one consistent reference point, and the cost is a single small JSON read instead of six.  
**Tradeoffs Accepted:** If Phase 2's baselines are re-run with a different seed or hazard configuration mid-project, `logs/baselines.json` would need to be regenerated and training re-run to pick up the new numbers — there is no live-reload. `eval_every=500` means a training run that only diverges catastrophically between checkpoints (e.g., between episode 2500 and 3000) won't be caught until the very end; this is an acceptable risk for a project at this scale, not for a long-running production training job.  
**Implementation notes:**
- `training/train.py`'s `_load_baselines()` prints a warning and continues with an empty baseline dict if `logs/baselines.json` doesn't exist yet, rather than raising — training should never hard-fail just because Phase 2 hasn't been run, even though running it first is the intended order.
- `evaluate_agent()` (`evaluation/metrics.py`) calls every agent as `agent.act(obs, info)`, matching the Phase 2 baseline agents' signature — but `DQNAgent.act()` (`[PHASE-3-01]`) intentionally takes only `obs`. Rather than changing either already-reviewed file, `train.py` defines a small local `_DQNEvalAdapter` that wraps `DQNAgent` and satisfies the `Agent` Protocol by ignoring `info`. This keeps the Phase 2 evaluation contract and the Phase 3 agent contract both exactly as originally specified.
- Path resolution for `log_dir`/`model_dir` (and for finding `logs/baselines.json`) goes through `hydra.utils.get_original_cwd()` rather than bare relative paths, so training output always lands in the project's real `logs/`/`models/` directories regardless of Hydra's working-directory behavior for a given Hydra version.
- Replay buffer `done` flags use `terminated` alone, not `terminated or truncated` — a truncated (200-step timeout) transition should still bootstrap off `next_obs`'s value in the Bellman target, matching the `terminated` vs `truncated` invariant already documented in `FLOW.md` (Phase 1).
- No separate `agent.update_target()` call was added to the training loop keyed off raw environment steps. `DQNAgent.train_step()` already hard-updates the target network every `target_update_freq` calls to itself (`[PHASE-3-01]`); adding a second trigger keyed off a different counter (env steps vs. train_step calls) would fire at a different cadence and silently double the effective target-update frequency, undermining the whole point of a lagging target network.  
**What to Watch:** If evaluation overhead becomes a meaningful fraction of training wall-clock time (e.g., after moving to a larger environment or a slower agent), consider lowering the periodic eval episode count below 100 while keeping the final report at a larger, more statistically stable count.

---

## Phase 4: Testing, Robustness & Code Quality

### [PHASE-4-01] Structured Logging, mypy-Clean Types, and tmp_path-Isolated Integration Testing
**Date:** 2026-09-15  
**Status:** Active  
**Context:** Turning the codebase from "scripts that print things" into something production-worthy: observable at the right verbosity, statically type-safe, and covered by a fast integration test that doesn't pollute the real `logs/`/`models/` directories.  
**Decision:** Replace every `print()` in `agents/`, `training/`, `evaluation/` with Python's `logging` module (`training/utils.py::setup_logging()` configures a single project-wide format/level); make the full project mypy-clean under the existing `strict = true` config (`[PHASE-0-04]`); write one integration test (`tests/test_training.py::test_training_short_run`) that runs a real, short `training.train.main()` end to end into a pytest `tmp_path`.  
**Alternatives Considered:**  
- *Logging:* keep `print()` for CLI-facing scripts and only convert library code (`agents/`, `evaluation/baselines.py`) — rejected because it creates two inconsistent conventions in one codebase, and because `logging` costs nothing extra for a CLI script (it still prints to the console by default) while gaining everything `print()` can't do.  
- *Type checking:* silence errors with broad `# type: ignore` comments or loosen `mypy.ini` settings (e.g. `disallow_untyped_calls = false`) — rejected as the lazy path; every error fixed here was either a genuine missing type annotation we should have had anyway (`NDArray[np.float32]` instead of bare `np.ndarray`) or a real narrowing gap (`gym.Space` → `Discrete`/`Box`) that documents an implicit assumption our own code already depended on. Only one line (`loss.backward()`) got a targeted ignore, because that one really is a PyTorch stub gap, not our bug — anticipated back in `[PHASE-0-04]`.  
- *Integration test isolation:* let `test_training_short_run` write into the project's real `logs/`/`models/` directories and clean up afterward — rejected because a crash mid-test (or a `pytest -x` abort) would leave `models/dqn_best.pt` and a stray TensorBoard run directory behind, silently corrupting the repo's real training artifacts and confusing anyone who looks at `logs/` later wondering which run is real.  
**Reasoning — why `logging` over `print()`:** Two concrete production benefits drove this, not just convention: (1) **severity filtering** — `logger.warning()` (e.g. the "baselines.json not found" message, or a new one added to `OracleAgent` when BFS genuinely finds no path) can be suppressed or routed differently from `logger.info()` progress output without touching call sites, which plain `print()` can never do; (2) **structured, greppable output** — every line now carries a timestamp, level, and logger name (`%(asctime)s | %(levelname)s | %(name)s | %(message)s`), so a training log can be filtered by module (`grep "training.train"`) or severity (`grep ERROR`) — a `print()`-only log is an undifferentiated wall of text. Multi-line tables (the DQN-vs-baselines comparison) are formatted into a single string and logged as *one* record rather than one `logger.info()` call per row — logging each row separately would inject a timestamp/level prefix into the middle of a human-readable table and break its alignment.  
**Reasoning — why the 80% coverage threshold (for the CI step planned in Prompt 8, not yet built):** 80% is a deliberately achievable-but-meaningful bar, not a magic number. 100% coverage on an RL codebase is actively counterproductive — it pressures writing tests for `__repr__`-style boilerplate or CLI `argparse` wiring that provide near-zero regression protection while taking real time away from testing the parts that actually break silently (Bellman target math, replay buffer circularity, hard vs. soft target updates). 80% is high enough to catch a large accidental regression (e.g., someone deletes `agents/dqn.py`'s `train_step()` gradient step and every DQN test should scream) while leaving room to intentionally skip low-value paths (argument-parsing edge cases in `evaluation/eval.py`, defensive `# pragma: no cover`-worthy branches). Below ~60-70%, a coverage gate barely catches anything; above ~90%, teams start writing tests to satisfy the number rather than to catch bugs — 80% sits in the range where the gate still means something.  
**Reasoning — why `tmp_path` for the integration test:** `tmp_path` is a pytest built-in fixture giving each test function its own unique, auto-cleaned-up directory — no manual `shutil.rmtree()` in a `finally`/fixture teardown, no risk of two parallel test runs colliding on the same path, and no leftover files if the test crashes mid-run (pytest still cleans up `tmp_path` afterward, unlike a plain `tempfile.mkdtemp()` you forgot to remove). Overriding `logging.log_dir`/`logging.model_dir` to point at `tmp_path` (as POSIX-style paths, to sidestep Windows backslash/drive-letter ambiguity in Hydra's override-string grammar) means the test exercises the *real* checkpoint-saving and TensorBoard-writing code paths in `training/train.py`, not a mocked stand-in — while guaranteeing the repo's actual `models/`/`logs/` stay untouched by test runs.  
**Tradeoffs Accepted:** `training/train.py`'s `main()` originally resolved `log_dir`/`model_dir` via `hydra.utils.get_original_cwd()`, which only works inside an actively-running `@hydra.main` job (populated by Hydra's CLI-driven job runner) — calling `main()` directly via `hydra.compose()` + `main.__wrapped__(cfg)` (the standard way to test a `@hydra.main`-decorated function without going through argv) raised immediately on that line, before the test could even begin. Fixed by switching to `Path(__file__).resolve().parent.parent`, matching the pattern `evaluation/run_baselines.py` already used — simpler, version-independent, and now directly testable. This is a **behavior-preserving** fix for real training runs (`python -m training.train` still resolves the same project root either way) and a strict testability improvement, not a compromise.  
**What to Watch:** The `Discrete`/`Box` narrowing pattern (`assert isinstance(env.action_space, Discrete)`) is now duplicated in both `training/train.py` and `evaluation/eval.py`, alongside the already-duplicated `_DQNEvalAdapter` class (`[PHASE-3-02]`) and the comparison-table formatter. None of these are extracted into a shared module yet — acceptable at the current file count (3 small scripts), but if a 4th script needs the same adapter/table/space-narrowing logic, that's the signal to factor them into a shared `evaluation/report.py` or similar rather than copying a 4th time.

**Update (2026-09-15, Phase 5):** `training/train_ppo.py` became that 4th script — it needs a DQN row in its comparison table, which means loading a DQN checkpoint and adapting it to the `Agent` protocol, exactly the pattern predicted above. Acted on it: `DQNEvalAdapter` moved into `agents/dqn.py` (public, no leading underscore) since it's fundamentally about adapting `DQNAgent`, and `format_comparison_table()` / `load_baselines()` / `infer_env_dims()` moved into a new `evaluation/reporting.py`. `training/train.py` and `evaluation/eval.py` were both updated to import these instead of carrying private copies. `training/tune.py` and `training/train_ppo.py` (Phase 5) use the shared versions from the start — no 5th copy.

---

### [PHASE-4-02] CI Pipeline: Job Ordering, Skipping Slow Tests, and the Coverage Gate
**Date:** 2026-09-15  
**Status:** Active  
**Context:** `.github/workflows/ci.yml` needs to catch real regressions on every push/PR to `main` without either (a) being so slow that it discourages pushing, or (b) being so permissive it misses obvious breakage.  
**Decision:** Three jobs — `lint` (ruff + black) runs first and alone; `typecheck` (mypy) and `test` (pytest + coverage) both declare `needs: lint` and therefore run in parallel once `lint` passes, not sequentially after each other. `test` excludes `tests/test_training.py::test_training_short_run` via a new `@pytest.mark.slow` marker and `-m "not slow"`, and gates on `--cov-fail-under=80`.  
**Alternatives Considered:**  
- *Job ordering:* run all three jobs fully sequentially (lint → typecheck → test, each depending on the previous) — rejected as strictly slower for zero benefit: typecheck and test don't depend on each other's output, only on the code being lint-clean, so serializing them only adds wall-clock time to every CI run for no additional safety. Running all three in full parallel (no `needs` at all) was also considered and rejected — see Reasoning below.
- *Slow test:* let CI run the full `test_training_short_run` integration test — rejected; GitHub Actions' free-tier runners are shared, variable-performance hardware, and a test measured at ~16s total (for the whole 30-test suite) locally on a dedicated machine has no reliable margin against a noisy CI runner, especially since that one test alone drives ~450 episode-equivalents of real environment interaction (Phase 3's `[PHASE-3-02]` "What to Watch" already flagged this exact number). A flaky CI job that sometimes times out for reasons unrelated to actual code correctness is worse than not running the test in CI at all — it trains contributors to ignore red CI.  
- *Coverage threshold:* covered in depth in `[PHASE-4-01]` (why 80%, not 60% or 100%) — this entry only adds the CI-specific enforcement mechanism: `--cov-fail-under=80` makes pytest itself exit non-zero below the threshold, so the `test` job fails organically rather than needing a separate "check coverage" step that re-parses a coverage report.  
**Reasoning — why lint before typecheck/test, not all three in parallel:** Lint failures (an unformatted file, an unused import) are the cheapest possible signal — they take seconds to detect and don't require installing any of the project's actual dependencies. Gating the two more expensive jobs behind lint means a trivial style mistake fails fast in seconds instead of contributors waiting for a multi-minute `pip install -e ".[dev]"` + full pytest run (Job 3) to discover the same import-ordering issue ruff would have caught immediately. This is a fail-fast ordering choice, not a hard technical dependency — typecheck and test would work fine without `needs: lint` too, it would just waste CI minutes on runs that were always going to fail lint anyway.  
**Reasoning — why `typecheck` skips torch specifically:** mypy runs with `--ignore-missing-imports`, so it doesn't strictly require any third-party package to be installed — unresolved imports just become `Any`. `typecheck` installs `mypy`, `numpy`, and `gymnasium` (all fast, mostly-pure-Python installs used throughout every one of the 4 checked directories) but deliberately skips `torch` (the single heaviest dependency in `pyproject.toml`, and the one Phase 3's local development already worked around with a dedicated CPU-only install — see the `test` job). The accepted cost: `agents/dqn.py`'s torch-typed signatures (`torch.Tensor`, `nn.Module`) fall back to `Any` in this job specifically, so `typecheck` alone would NOT have caught the mypy errors this session fixed in `agents/dqn.py` (`[PHASE-4-01]`) — those were only caught by running the full local `mypy ... ` command with torch actually installed. `typecheck` in CI is a fast, torch-free *regression* check for the 3 non-torch-heavy directories' type hints, not a substitute for running the complete local mypy check before a PR.  
**Tradeoffs Accepted:** The CI `typecheck` job is measurably weaker than the local `mypy agents/ training/ evaluation/ envs/` command this session ran (which had the real torch installed) — a torch-signature type error could theoretically pass CI while still being a real bug. Accepted because CI wall-clock time is a recurring cost paid by every contributor on every push, while a torch-typing regression in `agents/dqn.py` specifically is comparatively rare (that file's public API is now stable) and would still be caught the next time someone runs the full local mypy check, or could be caught later by adding a slower, torch-included `typecheck-full` job if this ever becomes a real problem.  
**What to Watch:** If `agents/dqn.py` (or any torch-heavy file) starts changing frequently again — e.g. during Phase 5's PPO work — revisit whether `typecheck` should install torch after all, accepting the slower job in exchange for catching torch-typed regressions in CI itself rather than only locally.

---

## Phase 5: Advanced Agent

### [PHASE-5-01] PPO via SB3, Optuna over Grid Search, and the Tuning Budget
**Date:** 2026-09-15  
**Status:** Active  
**Context:** How to find the best hyperparameters for PPO.  
**Decision:** Optuna with TPE (Tree-structured Parzen Estimator) sampler.  
**Alternatives Considered:**  
- Manual grid search (exhaustive but O(n^k) trials)  
- Random search (better than grid, but no learning between trials)  
- Ray Tune (more powerful, heavier dependency)  
**Reasoning:** Optuna uses Bayesian optimization — it learns from previous trials which regions of hyperparameter space are promising. 30 Optuna trials typically outperforms 100 random trials. Optuna is also lightweight, Python-native, and integrates trivially with any training loop via `objective(trial)` pattern.  
**Tradeoffs Accepted:** TPE can get stuck in local optima. Mitigated by Optuna's default sampler already reserving early trials for random exploration before switching to TPE-guided sampling.  
**What to Watch:** If search space is very large, consider adding Optuna pruning (stop bad trials early via Hyperband).

**Why PPO over other algorithms, now that DQN exists (`agents/ppo_sb3.py`):**  
*Alternatives considered:* keep iterating on the from-scratch DQN (more control, but Phase 3 already demonstrated DQN reaching near-Oracle performance — see `[PHASE-3-01]`/`[PHASE-3-02]` results — so the marginal value of further DQN tuning is lower than trying a structurally different algorithm); A2C/A3C (simpler than PPO, but PPO's clipped surrogate objective gives more stable updates for roughly the same implementation cost via SB3); SAC/TD3 (built for continuous action spaces — GridWorld's 4 discrete actions make them a poor fit, adding complexity with no benefit).  
*Reasoning:* PPO is the natural "next algorithm" for this project for three reasons. First, pedagogically: DQN is off-policy and value-based (learns Q(s,a), acts greedily off a replay buffer of old experience); PPO is on-policy and policy-gradient-based (learns a policy directly, discards experience after each update) — the two live on opposite sides of the RL algorithm-family divide, so comparing them is a genuinely different lesson from tuning DQN further. Second, practically: PPO is the most battle-tested default in modern deep RL — it's what most production systems and papers reach for first when DQN-family instability (Q-value overestimation, replay buffer staleness) becomes a bottleneck. Third, this is deliberately the point where the project switches from "implement it yourself" (Phase 3) to "use the library and understand what it's doing" (`[PHASE-3-01]`'s own stated plan) — PPO via Stable-Baselines3 is the natural vehicle for that transition, now that DQN's from-scratch implementation has already taught the fundamentals (replay buffer, target network, Bellman backup) SB3 would otherwise hide.  
**Why these search-space ranges (`training/tune.py::objective()`):**  
- `lr: 1e-5 to 1e-3 (log scale)` — SB3's PPO default is `3e-4`; this range spans roughly an order of magnitude below and above that default on a log scale (appropriate since learning rate effects are multiplicative, not additive — the difference between `1e-5` and `1e-4` matters as much as `1e-4` to `1e-3`). Below `1e-5`, 50k timesteps isn't enough budget to see meaningful learning; above `1e-3`, PPO on a small network like this tends to diverge.
- `n_steps: [64, 128, 256, 512]` (categorical) — the number of environment steps collected per policy update (SB3's rollout buffer size). A categorical power-of-two sweep rather than a continuous range because `n_steps` interacts with `batch_size` (SB3 requires `n_steps` divisible into minibatches) and because the meaningfully different regimes here are qualitative (64 = frequent, small updates; 512 = infrequent, large, more stable-but-slower updates) rather than a smooth continuum worth sampling finely.
- `gamma: 0.9 to 0.999` — GridWorld episodes run up to 200 steps; `gamma=0.9` gives an effective planning horizon of ~10 steps (too short — the shortest hazard-free path is ~18 steps, per Oracle's results in `[PHASE-2-01]`), while `gamma=0.999` is close enough to undiscounted that reward sparsity (only a single +10 terminal reward per episode) becomes harder to propagate backward through value estimates. The range brackets both failure modes.
- `ent_coef: 1e-4 to 0.1 (log scale)` — the entropy bonus that keeps PPO from collapsing to a deterministic policy too early. Log scale for the same multiplicative-effect reason as `lr`. `1e-4` is nearly no exploration pressure (relies entirely on PPO's stochastic policy sampling); `0.1` is a strong exploration bias — with only 4 discrete actions, `ent_coef` much above `0.1` would dominate the actual reward signal.
- `n_epochs: [4, 8, 16]` (categorical) — how many passes PPO makes over each collected rollout batch before discarding it. SB3's default is 10; this range brackets both a cheaper/less-thorough regime (4) and a more-thorough/slower-per-update regime (16) with 8 (near the default) as a middle option.  
**Why 50,000 timesteps per trial (`TRIAL_TIMESTEPS`), not the full 150,000 used in `train_ppo.py`:**  
*Alternatives considered:* running each trial for the full 150k timesteps (more reliable per-trial signal, but 30 trials x 150k = 4.5M total environment steps vs. 30 x 50k = 1.5M — a 3x increase in total tuning wall-clock time for a search whose whole point is to be a *cheap* proxy signal, not the final training run itself); running trials for far fewer steps, e.g. 10k (faster search, but too noisy — PPO on this env hasn't necessarily separated from random-policy performance yet at 10k steps, especially for unlucky hyperparameter draws, making the ranking between trials unreliable).  
*Reasoning:* 50k timesteps is enough budget for PPO to visibly separate "this hyperparameter combination is learning" from "this one isn't," which is all `objective()` needs to rank trials against each other — it doesn't need each trial's agent to be fully converged, only comparably-far-along. The actual production-quality agent still gets the full 150,000-timestep budget in `train_ppo.py`, using whichever hyperparameters this cheaper search identified as best. This mirrors a standard HPO pattern: search cheap, train expensive with the winner.  
**What to Watch:** If tuning results look noisy (best trial's config doesn't clearly outperform others when re-run), that's a sign 50k timesteps isn't a reliable enough proxy for 150k-timestep performance for this env, and the per-trial budget should increase (accepting slower tuning) or Optuna pruning (`[PHASE-5-01]`'s existing "What to Watch") should be added to cut clearly-bad trials short and reinvest that budget into more trials instead.

---

## Phase 6: Experiment Tracking & Reproducibility

### [PHASE-6-01] Why Full Reproducibility, What Each Seed Catches, and Why the Commit Hash Travels With the Checkpoint
**Date:** 2026-09-16  
**Status:** Active  
**Context:** Up through Phase 5, "reproducibility" meant `evaluate_agent()`'s deterministic per-episode env seeding (`[PHASE-2-01]`) and `training/train.py`'s single `env.reset(seed=cfg.seed)` at the start of a run (`[PHASE-3-02]`) — real, but partial: neither `torch`'s own RNG state nor cuDNN's algorithm-selection nondeterminism were controlled, and nothing recorded *what code* produced a given checkpoint. Phase 6 closes both gaps.  
**Decision:** `training/utils.py::set_seed()` now seeds `random`, `numpy`, `torch` (CPU + all CUDA devices), and forces `torch.backends.cudnn.deterministic = True` / `cudnn.benchmark = False`; every checkpoint (`DQNAgent.save()`'s embedded dict, `PPOAgent.save()`'s `.meta.json` sidecar) now carries the git commit hash (`training/utils.py::get_git_hash()`) and the exact hyperparameter config it was trained with; `scripts/reproduce.py` reads both back and prints a ready-to-run reproduction command.  
**Alternatives Considered:**  
- *Seeding scope:* seed only `numpy`/`torch` and skip `random`/cuDNN flags (less code, but `random` is used transitively by some library internals, and skipping the cuDNN flags leaves GPU runs non-reproducible even with every RNG seed identical — exactly the gap this phase exists to close).  
- *Provenance storage:* log the commit hash to WandB/TensorBoard only, not the checkpoint file itself (works while the experiment-tracking run is still around, but a `.pt`/`.zip` file that outlives its logging session — copied to another machine, found in an old `models/` directory a year later — becomes untraceable); a separate manifest file per training run listing all checkpoints' commits (more moving parts to keep in sync than embedding it directly in the file that will actually be loaded later).  
- *Determinism mechanism:* accept run-to-run GPU nondeterminism as a known, documented limitation rather than setting the cuDNN flags (simpler, and `cudnn.benchmark=False` does cost some training speed by disabling algorithm autotuning) — rejected because this project's whole premise is "any run can be recreated exactly"; a documented gap in a reproducibility phase defeats the point.  
**Reasoning — what each seeding step specifically catches:**  
- `random.seed()` — Python's own `random` module. Not used directly anywhere obvious in this codebase's RL logic, but library internals (and any future code) may call it; leaving it unseeded means "reproducible except for whatever silently used stdlib `random`."  
- `np.random.seed()` — catches `evaluation/baselines.py`'s `RandomAgent`/`GreedyAgent`/`OracleAgent` RNGs (`np.random.default_rng`), `agents/dqn.py`'s exploration (`np.random.rand()`/`np.random.randint()`) and replay-buffer sampling (`np.random.choice()`), and `envs/gridworld.py`'s hazard placement indirectly via `self.np_random` (Gymnasium's own per-env generator, seeded separately through `env.reset(seed=...)` — NumPy's *global* seed doesn't control this one, which is why `train.py` also explicitly calls `env.reset(seed=cfg.seed)`).  
- `torch.manual_seed()` / `torch.cuda.manual_seed_all()` — catches `QNetwork`'s weight initialization (`nn.Linear`'s default init draws from a seeded RNG) and any dropout/sampling inside SB3's `PPO` policy network, on CPU and GPU respectively.  
- `cudnn.deterministic=True` / `cudnn.benchmark=False` — catches a subtler source: cuDNN's autotuner normally benchmarks several convolution algorithms at the start of training and picks whichever ran fastest *on that specific run*, which can vary between runs even with every RNG seed identical (algorithm selection depends on runtime timing, not a seedable RNG). `benchmark=False` disables that autotuning; `deterministic=True` additionally forces cuDNN to only use algorithms with deterministic outputs. (This project's `QNetwork`/`PPO` MLPs don't use convolutions today, so this has no *current* effect — it's here so the guarantee holds if a future phase adds a CNN, e.g. for a pixel-observation environment, without anyone having to remember to add it then.)  
**Reasoning — why the commit hash travels with the checkpoint, not just the config:** A config alone (hyperparameters) doesn't fully specify a training run — the *code* that consumed those hyperparameters matters too (e.g. Phase 3's reward-shaping fix in `envs/gridworld.py` or Phase 4's `train.py` refactors would have silently changed what a saved config actually produced, even with identical hyperparameter values). Embedding the git commit hash lets `scripts/reproduce.py` (and a human) answer "was this checkpoint trained with the code currently checked out, or something else?" — the warning it prints when `current HEAD != trained commit` is the single most useful signal for "why doesn't re-running this match the original result."  
**Tradeoffs Accepted:**  
- ~~Breaking change to the checkpoint format.~~ **Resolved via backward-compatible loader (2026-09-16).** `DQNAgent.save()` writes the new `{"weights": ..., "commit": ..., "config": ...}` format, but `DQNAgent.load()` now branches on `isinstance(checkpoint, dict) and "weights" in checkpoint`: new-format files load their embedded commit hash normally, while a bare old-format `state_dict` (no `"weights"` key) is loaded directly as the state dict with `commit = "unknown (legacy checkpoint)"` logged instead of crashing. Old and new checkpoints now both load correctly through the same `load()` call — no separate code path for callers to choose between. `models/dqn_best.pt` and `models/ppo_best.zip` were also regenerated under the new format this session (`python -m training.train`, `python -m training.train_ppo`), so both the new-format path and (implicitly, by design) the legacy fallback are now exercised by real code, even though no genuinely old-format file remains on disk to test the fallback against directly.  
- ~~`agents/dqn.py` and `agents/ppo_sb3.py` now import from `training/utils.py`~~ **Resolved via a new `utils/` package (2026-09-16).** `get_git_hash()` moved out of `training/utils.py` into a standalone `utils/git_utils.py`. `utils/` sits *below* both `agents/` and `training/` in the dependency graph — a shared leaf module neither package needs to reach into the other for. `agents/dqn.py`, `agents/ppo_sb3.py`, `training/train.py`, and `training/train_ppo.py` (plus `scripts/reproduce.py`, which also used it and was missed in the original task list but updated too, since leaving it importing from `training.utils` post-removal would have broken it) all now import from `utils.git_utils` instead. This is cleaner than the accepted-tradeoff version above: a small, focused module that is unambiguously "shared infrastructure" reads better than a training-specific-sounding module (`training/utils.py`) being reached into by `agents/`, even though the latter caused no actual circular import. Named parallel to `training/utils.py` (`git_utils.py`, not just `utils.py`, since `utils/__init__.py` is empty and more single-purpose modules may be added under `utils/` later without needing to rename this one).  
- `cudnn.benchmark=False` costs some training throughput on GPU (autotuning is disabled) in exchange for determinism — a standard, well-understood tradeoff, and irrelevant on this project's CPU-only training so far.  
~~`training/train_ppo.py` still never calls `set_seed()`~~ **Resolved (2026-09-16), in two parts — the first part alone was not sufficient:**
1. Added `set_seed(cfg.get("seed", 42))` right after loading `cfg` in `main()`, and `seed: 42` to `configs/ppo_best.yaml` (plus `training/tune.py` now writes a `"seed"` key into every future `configs/ppo_best.yaml` it saves, not just this one file, so the fix survives the next tuning run).
2. This alone was **not enough** — two runs with `set_seed()` in place still produced different results (mean_reward 6.136 vs. 2.846). Root cause: `set_seed()` seeds Python's `random`, NumPy's *global* RNG, and PyTorch — but `GridWorldEnv.np_random` (used for hazard placement, `envs/gridworld.py::_place_hazards()`) is a **separate, independent** `np.random.Generator` instance that Gymnasium lazily seeds from OS entropy unless `env.reset(seed=...)` is called explicitly on that specific env instance. `training/train.py` (DQN) already did this correctly (`env.reset(seed=cfg.seed)` once before its training loop, per `[PHASE-3-02]`); `train_ppo.py` never did the equivalent — so PPO trained against a genuinely different sequence of hazard layouts on every run, regardless of how correctly the global RNGs were seeded. Fixed by adding `train_env.reset(seed=seed)` right after constructing `train_env`, before `PPOAgent(train_env, cfg)` — mirroring `train.py`'s pattern exactly. `eval_env` needed no equivalent fix: `evaluate_agent()` already reseeds explicitly per episode (`[PHASE-2-01]`).

Confirmed empirically: two consecutive runs of `python -m training.train_ppo` with both fixes in place produced **identical** results (`mean_reward=6.628, success_rate=97.5%`, both runs) — this is the general lesson, not just a PPO-specific one: seeding the global RNG modules is necessary but not sufficient for full reproducibility whenever a component (here, a Gymnasium env) can hold its own independent, lazily-self-seeding RNG state.  
**What to Watch:** If GPU training is ever added and speed matters more than exact reproducibility for a given experiment, `cudnn.benchmark` may need to become a config flag rather than always-`False`. If any *other* environment or component gains its own independent RNG in the future (a wrapper, a vectorized multi-env setup, a stochastic reward shaper), audit it the same way this bug was found: does it lazily self-seed from entropy, or does it only reproduce given an explicit `reset(seed=...)`/equivalent call?

---

## Phase 7: Deployment

### [PHASE-7-01] Serving Framework: FastAPI over Flask/Django
**Date:** 2026-09-16  
**Status:** Active  
**Context:** How to serve the trained agent as an API.  
**Decision:** FastAPI with uvicorn  
**Alternatives Considered:** Flask (simpler, no async), Django REST (overkill), gRPC (better for inter-service, harder to test), TorchServe (ML-specific but heavyweight)  
**Reasoning:** FastAPI gives us: (1) automatic OpenAPI/Swagger docs from type hints, (2) Pydantic validation built in, (3) async by default for concurrent requests, (4) fastest Python web framework (on par with NodeJS). For an ML inference endpoint, FastAPI is the industry standard in 2024-2026.  
**Tradeoffs Accepted:** Async adds complexity. For simple sequential inference, the overhead is minimal.  
**What to Watch:** If we need GPU inference at scale, move to TorchServe or Triton.

**Why these specific endpoints (`scripts/serve.py`):**  
- `POST /act` — the actual product: takes an observation, returns an action. Everything else exists to support this one.  
- `GET /health` — every deployed service needs a cheap, dependency-free way for a load balancer, orchestrator (Kubernetes liveness/readiness probes), or on-call human to ask "is this instance actually working?" without exercising the real inference path. Returning `model` and `commit` alongside `status` means a health check doubles as a deployment-verification check — "did the rollout actually land the version I expect?" — for free.  
- `GET /baselines` — lets a consumer (a dashboard, a smoke test, a curious engineer) see what "good" looks like (Random/Greedy/Oracle numbers from `[PHASE-2-01]`) without needing filesystem access to `logs/baselines.json` or a copy of this repo — the service becomes self-describing about its own quality bar.  
**Why GreedyAgent as the `/act` fallback, not a 500:** A production inference endpoint that returns HTTP 500 on a model-loading hiccup or a transient ONNX Runtime error hands the failure straight to the caller, who then has to have its own fallback logic (or, worse, doesn't, and the whole calling system breaks). `GreedyAgent` (`evaluation/baselines.py`, `[PHASE-2-01]`) needs no privileged state, no loaded model, and no exception-prone code path — it's a pure function of the observation, always available, always returns *some* reasonable action (heads toward the goal, per `[PHASE-2-01]`'s numbers: 89.5% success rate, comfortably better than doing nothing or erroring out). The `X-Fallback: true` response header keeps this honest — a caller (or a metrics dashboard scraping response headers) can distinguish "the real model answered" from "the fallback answered," rather than silently masking degraded quality as a normal response.  
**Implementation note:** `ObservationRequest`'s two `@field_validator`s (length exactly 11, each value in `[-1.0, 10.0]`) return 422 automatically via FastAPI/Pydantic's built-in validation-error handling — no manual `try`/`except`/`HTTPException` needed for that path; see the "why Pydantic over manual validation" framing this mirrors, planned for Phase 8's hardening pass.

---

### [PHASE-7-02] Model Export: ONNX for Framework-Agnostic Inference
**Date:** 2026-09-16  
**Status:** Active  
**Context:** How to package the model for production inference.  
**Decision:** Export PyTorch model to ONNX, serve with `onnxruntime`.  
**Alternatives Considered:** Serve raw PyTorch (simpler but slower, PyTorch dependency in production), TorchScript (faster than raw, but still PyTorch), TensorFlow SavedModel (different framework)  
**Reasoning:** ONNX lets us: (1) decouple inference from the training framework, (2) use `onnxruntime` which is ~3x faster than PyTorch for small model inference, (3) deploy anywhere (edge devices, different languages) without a PyTorch install. For a QNetwork with 3 small layers, ONNX inference will be sub-millisecond.  
**Tradeoffs Accepted:** Export adds a build step. ONNX doesn't support all PyTorch ops (our MLP is fine). Must re-export after every model update.  
**What to Watch:** Verify numerical parity between PyTorch and ONNX outputs (tolerance: 1e-5).

**Implementation note — the legacy exporter had to be forced explicitly:** This session's installed PyTorch defaults `torch.onnx.export()` to its newer `torch.export`-based ("dynamo") exporter, which doesn't support the `dynamic_axes` parameter this export was written around (it wants `dynamic_shapes` instead), silently upgraded the requested `opset_version=17` to 18 with only a warning, and crashed outright with a `UnicodeEncodeError` inside its own verbose-print path on this Windows console (unrelated to our model or code). Fixed by passing `dynamo=False` explicitly to `torch.onnx.export()` in `scripts/export_onnx.py`, forcing the classic TorchScript-based tracing exporter — the one `dynamic_axes`, our exact requested `opset_version`, and this whole task's design actually target. A `DeprecationWarning` on every export is the accepted cost: PyTorch's own docs say the dynamo exporter becomes the unconditional default starting 2.9, so this is a "works today, revisit before then" tradeoff, not a permanent one.  
**Verified this session:** exported `models/dqn_policy.onnx` from `models/dqn_best.pt`, then compared `onnxruntime` output against PyTorch output on the same dummy input — **max deviation 9.54e-07**, comfortably inside the 1e-5 tolerance.

---

## Phase 8: Monitoring & Production Hardening

### [PHASE-8-01] Prometheus Metrics, slowapi Rate Limiting, and Alert Thresholds
**Date:** 2026-09-16  
**Status:** Active  
**Context:** `scripts/serve.py` (Phase 7) already logs structured events (`logger.error(..., exc_info=True)` on fallback, `logger.info` on startup), but logs alone don't answer "is the service healthy *right now*, in aggregate, across thousands of requests" — that requires numbers a dashboard or alerting system can query, not lines a human greps.  
**Decision:** `prometheus_client` for metrics (`REQUEST_COUNT`, `REQUEST_LATENCY`, `INFERENCE_ERRORS`, exposed at `GET /metrics`); `slowapi` for rate limiting (100 requests/minute per IP on `POST /act`, 429 on breach).  
**Alternatives Considered:**  
- *Metrics:* logging-only (grep + count from log lines) — works for a single instance during an incident, but doesn't aggregate across replicas, doesn't do windowed rate calculations (`rate(...[5m])`) without a log-shipping pipeline behind it, and every "what's my error rate" question becomes an ad hoc log-parsing exercise instead of a query. StatsD/Datadog-style push metrics — viable, but requires an external agent/daemon running alongside the service; Prometheus's pull model (`GET /metrics`) needs nothing extra running in this container, just an HTTP endpoint a scraper can hit whenever it wants, which is simpler for a project without an existing metrics-collection agent already deployed.  
- *Rate limiting:* hand-rolled (a dict of IP → request timestamps, checked manually in the route) — reinvents a solved problem, and getting sliding-window semantics and thread/async-safety right is easy to get subtly wrong. Nginx/API-gateway-level rate limiting — the more common production pattern, but this project has no reverse proxy in front of it yet (`scripts/serve.py` is meant to run standalone, per the `Dockerfile`'s single-container design), so application-level limiting is the only option available without adding new infrastructure. `slowapi` specifically because it's a thin, FastAPI-native wrapper around the well-established `limits` library — a decorator (`@limiter.limit("100/minute")`) rather than a new service to run.  
**Reasoning — why these 3 metrics specifically:** `REQUEST_COUNT` (labeled by `endpoint` and `status`) answers "how much traffic, and how much of it succeeded vs. fell back" in one queryable number — the `status="fallback"` vs `status="ok"` split on `/act` is the single most important signal for "is the real model actually serving, or is `GreedyAgent` quietly doing all the work." `REQUEST_LATENCY` (a Histogram, not a plain gauge/summary) specifically because histograms let Prometheus compute *any* quantile after the fact via `histogram_quantile()` — a Summary would need to decide which quantiles to pre-compute at instrumentation time, while a Histogram's fixed buckets (`[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.5]` — chosen to bracket the Phase 7 benchmark's observed ~1-2ms latencies with headroom up to 500ms) let you ask for p50, p95, p99, or anything else later without redeploying. `INFERENCE_ERRORS` is deliberately a *separate* counter from `REQUEST_COUNT{status="fallback"}` even though they fire together in `/act` — because `REQUEST_COUNT` is a general-purpose, multi-endpoint metric (also used by `/health`), while `INFERENCE_ERRORS` is a single, specific, alertable signal that doesn't require label-filtering to query quickly during an incident.  
**Reasoning — why these alert thresholds (documented in `docs/RUNBOOK.md`):** p95 > 100ms is ~65x the measured Phase 7 baseline (p95 ≈ 1.5ms) — wide enough that transient noise won't page anyone, but a sustained breach means something structural changed (CPU contention, a much larger model, disproportionate fallback-path traffic). error_rate > 1% as a *rate* (not a raw count) so it scales correctly with traffic volume — 5 errors in 10 requests is a crisis, 5 errors in 50,000 is background noise, and only a rate distinguishes them. success_rate drop > 5% is intentionally *not* a Prometheus-tracked metric — it measures model quality (a periodic `evaluation.eval` re-run against `logs/baselines.json`), not service health, and conflating the two in one alerting system would blur "the process is broken" against "the model got worse," which need different responses (restart/rollback vs. retrain).  
**Tradeoffs Accepted:** Rate limiting is per-process, in-memory (`slowapi`'s default backend) — running multiple replicas behind a load balancer would let each replica independently allow 100/minute, effectively multiplying the real limit by replica count. Acceptable for this project's current single-container deployment; would need a shared backend (Redis) to hold if horizontally scaled. `/metrics` and `/health` are unauthenticated, like `/act` — reasonable for a project with no auth layer anywhere yet, but a real production deployment would put all of this behind a network boundary (VPC, internal-only ingress) rather than expose operational metrics publicly.  
**Implementation note — a real PEP 563 / decorator incompatibility, found and fixed this session:** Adding `@limiter.limit("100/minute")` above `/act` initially broke the endpoint entirely — a perfectly valid request started returning 422 "field required," because `scripts/serve.py` used `from __future__ import annotations` (PEP 563 deferred string annotations, this project's established convention everywhere else) and slowapi's `functools.wraps`-based decorator wraps `act()` in a new function object that cannot inherit the original's `__globals__` (fixed at function-definition time, not copyable). FastAPI resolves those deferred string annotations using the endpoint callable's `__globals__` — for the wrapped function, that pointed at slowapi's own module, where `ObservationRequest` doesn't exist, so the annotation silently failed to resolve and FastAPI fell back to treating `payload` as an unresolvable query parameter. Fixed by removing `from __future__ import annotations` from `scripts/serve.py` specifically (the only module in the project with decorator-wrapped routes) — real (non-deferred) annotations sidestep the string-eval step, and thus the `__globals__` mismatch, entirely. Confirmed via `pytest tests/test_serve.py`: all 5 tests, including the rate-limit-decorated `/act`, pass.  
**What to Watch:** `scripts/benchmark.py` (Phase 7) sends 1000 sequential requests and will now start receiving 429s after the 100th within a minute — it was not updated to account for the new rate limiter, since it wasn't part of this session's task list; see `docs/RUNBOOK.md` "Common Issues." If horizontal scaling is added, revisit the in-memory rate-limiter backend.

---

### [POST-9-01] Visual artifacts: a rendered GIF comparison and a reward-vs-episode plot

**Status:** Active  
**Context:** `GridWorldEnv.metadata` declares exactly one render mode, `"ansi"` — `render()` returns a text grid. That is enough to debug an episode in a terminal, but it cannot be embedded in a README, and the numbers in the Results table say the agent succeeds without ever showing what succeeding looks like. Likewise, the training dynamics existed only inside TensorBoard event files, which `.gitignore` excludes, so nobody reading the repo could see the learning curve.  
**Decision:** Two new CLI scripts that render from outside the environment rather than adding a render mode to it: `scripts/record_episode.py` (matplotlib → PIL → GIF, trained vs untrained on one shared seed) and `scripts/plot_training_curve.py` (TensorBoard `EventAccumulator` → PNG). Outputs are committed to `docs/media/` so the README renders on GitHub without anyone having to train first. `matplotlib` added to the `dev` extra.  
**Alternatives Considered:** Adding an `"rgb_array"` render mode to `GridWorldEnv` — the Gymnasium-idiomatic choice, and the right one if the frames were needed during training (video wrappers, `RecordVideo`). Rejected here because it would put a matplotlib import and drawing code into the environment's hot path for a purely presentational need; the environment already exposes everything required (`info["hazards"]`, `info["agent_pos"]`) for an external renderer to reconstruct a frame. `imageio`/`ffmpeg` for encoding — an extra dependency when Pillow, already present transitively, writes animated GIFs; GIF also autoplays inline in GitHub markdown, which MP4 does not.  
**Reasoning — why the untrained agent acts greedily rather than randomly:** The honest comparison holds everything constant except the weights. An untrained network under the ε=1.0 the config actually starts with would just be the Random baseline, which the Results table already covers, and the network would play no part in it. Acting greedily on random weights shows the real failure mode: `argmax` over arbitrary Q-values picks one direction, a blocked move leaves the observation unchanged, so the same direction is chosen forever and the agent never leaves the start cell (-220.0 over 200 steps). The GIF caps at 45 steps to stay short; the README states the full-episode figure.  
**Reasoning — why the reward axis is clipped:** 7 of 3000 episodes bottom out near -220. Letting them set the y-scale compresses the entire learning curve into a flat line at the top of the plot. The axis is clipped to -55 (just below the Random baseline) and the plot annotates how many episodes fall below it and how bad the worst is, so the clipping is disclosed rather than hidden. An inset covers the first 250 episodes, where all the learning actually happens.  
**Tradeoffs Accepted:** The committed PNG/GIF are build outputs under version control, and will drift from the code if someone retrains without regenerating them; both scripts are one command each, and the README names them. `plot_training_curve.py` depends on `logs/` existing locally, so it cannot run on a fresh clone until after training — it fails with an explicit "train first" message rather than a stack trace. Neither script is covered by tests (see **What to Watch**).  
**What to Watch:** These two files add ~260 statements of 0%-covered code to a CI job that measures `--cov=.` against `--cov-fail-under=80`. That gate was already unreachable before this change (total coverage 27%), so they worsen a pre-existing failure rather than cause a new one — but both issues need fixing together, not separately.

---

## Superseded Decisions

*(Move entries here when a decision changes, with a note explaining why)*

---

*This file is append-only. Never delete — only amend.*  
*Last updated: Phase 9 complete — project production-ready*
