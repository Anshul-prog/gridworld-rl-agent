# FLOW.md — Execution Flow Documentation

> This file documents how execution actually travels through the codebase.  
> **What calls what. In what order. Through which files.**  
> Updated after every phase. The section "🔴 Currently Modifying" always reflects the active work.

---

## How to Read This File

- **Arrows** (`→`) show function calls or data passing between components
- **File paths** are relative to project root (`rl_agent/`)
- **[IN]** = input to a function, **[OUT]** = output from it
- **🔴 Currently Modifying** = the section being changed in the current Claude Code session
- **⚠️ Seam** = boundary where one module hands off to another (watch for bugs here)

---

## System-Level Map

```
┌─────────────────────────────────────────────────────────────────┐
│                        Entry Points                              │
│   scripts/train.py    scripts/eval.py    scripts/serve.py        │
└──────────┬────────────────────┬──────────────────┬──────────────┘
           │                    │                  │
           ▼                    ▼                  ▼
┌──────────────────┐   ┌───────────────┐   ┌──────────────────────┐
│  training/       │   │ evaluation/   │   │  Serving Layer        │
│  train.py        │   │ eval.py       │   │  scripts/serve.py     │
│  (main loop)     │   │ metrics.py    │   │  (FastAPI)            │
└──────┬───────────┘   └───────┬───────┘   └──────────┬───────────┘
       │                       │                       │
       ▼                       ▼                       ▼
┌──────────────────┐   ┌───────────────┐   ┌──────────────────────┐
│  agents/         │   │ evaluation/   │   │  agents/             │
│  dqn.py (DQN)    │   │ baselines.py  │   │  dqn.py (inference)  │
│  ppo_sb3.py(PPO) │   │               │   │  (ONNX runtime)      │
└──────┬───────────┘   └───────────────┘   └──────────────────────┘
       │
       ▼
┌──────────────────┐
│  envs/           │
│  gridworld.py    │
│  (Gymnasium Env) │
└──────────────────┘
```

---

## Phase 1: Environment Execution Flow

### `GridWorldEnv.reset()` — Starting an episode

```
caller: env.reset(seed=42)
    │
    ▼
envs/gridworld.py: GridWorldEnv.reset(seed, options)
    │
    ├── super().reset(seed=seed)                      # gymnasium.Env seeds self.np_random
    ├── self.agent_pos = np.array([0, 0])              # Spawn agent at START_POS (0,0)
    ├── self.step_count = 0
    ├── self.hazard_positions = self._place_hazards()  # 5 unique cells, excludes (0,0) and (9,9)
    │       │
    │       └── WHILE len(hazards) < 5:
    │               x = self.np_random.integers(0, 10)
    │               y = self.np_random.integers(0, 10)
    │               add (x, y) if not start/goal (set dedupes automatically)
    │
    ├── obs = self._get_obs()                          # Build observation vector
    │       │
    │       ├── obs[0:2] = self.agent_pos.astype(float32)   # [x, y] → floats 0-9
    │       └── obs[2:11] = self._get_neighborhood()        # 3x3 grid around agent
    │               │
    │               └── FOR dy in (-1, 0, 1):            # outer loop
    │                       FOR dx in (-1, 0, 1):         # inner loop
    │                           (nx, ny) = (x+dx, y+dy)
    │                           -1.0 if (nx, ny) out of [0,9] bounds
    │                           1.0  if (nx, ny) in self.hazard_positions
    │                           0.0  otherwise
    │
    ├── info = self._get_info()   # {"hazards": set, "step_count": 0, "agent_pos": (0, 0)}
    │
    └── return obs (shape: [11,], dtype float32), info (dict)

[IN]  seed: int | None, options: dict | None (unused, accepted for API compatibility)
[OUT] obs: np.ndarray shape (11,) dtype float32, info: dict
[⚠️ SEAM] Caller must not assume it can mutate info["hazards"] and affect the env —
          it is a fresh `set(self.hazard_positions)` copy, not a live reference
```

---

### `GridWorldEnv.step()` — One environment step

```
caller: action = agent.act(obs)   # action ∈ {0,1,2,3}
    │
    ▼
envs/gridworld.py: GridWorldEnv.step(action)
    │
    ├── action_int = int(action)                       # tolerate np.integer inputs
    ├── raise ValueError if action_int not in {0,1,2,3}
    ├── self.step_count += 1
    │
    ├── ACTION DECODE — _ACTION_DELTAS[action_int] → (dx, dy)
    │   action 0 (up)    → (dx=0,  dy=-1)
    │   action 1 (down)  → (dx=0,  dy=+1)
    │   action 2 (left)  → (dx=-1, dy=0)
    │   action 3 (right) → (dx=+1, dy=0)
    │
    ├── new_x, new_y = agent_x + dx, agent_y + dy
    │
    ├── BLOCK CHECK
    │   in_bounds = 0 <= new_x < 10 and 0 <= new_y < 10
    │   blocked   = (not in_bounds) OR (new_x, new_y) in self.hazard_positions
    │       — walls and hazards use the SAME blocking + penalty path
    │
    ├── REWARD (exactly one of the three branches below fires — not additive across branches)
    │   IF blocked:
    │       reward = -0.1 - 1.0 = -1.1           # wall OR hazard penalty; agent does NOT move
    │   ELSE:
    │       self.agent_pos = [new_x, new_y]      # MOVE — only path that changes position
    │       IF (new_x, new_y) == GOAL_POS (9,9):
    │           reward = 10.0                    # terminal reward — stands alone, no step cost
    │       ELSE:
    │           reward = -0.1                    # ordinary move, base step cost only
    │
    ├── TERMINATION CHECK
    │   terminated = (agent_pos == (9, 9))       # reached goal — can only be True if not blocked
    │   truncated  = (self.step_count >= 200)    # timeout, independent of terminated
    │
    ├── obs = self._get_obs(), info = self._get_info()
    │
    └── return obs, reward, terminated, truncated, info

[IN]  action: int ∈ {0,1,2,3} (numpy integer types accepted, coerced via int())
[OUT] obs: np.ndarray(11,) float32, reward: float, terminated: bool, truncated: bool, info: dict
[⚠️ SEAM] terminated vs truncated: different meanings for the agent's value estimate
          terminated=True → real end state (bootstrap target should be 0)
          truncated=True  → artificial cutoff (bootstrap target should still use next-state value)
[⚠️ SEAM] Hitting a wall/hazard and reaching the goal are mutually exclusive within one
          step() call — the agent either fails to move (-1.1 total), moves and reaches
          the goal (+10.0 total, no step-cost stacking), or moves without terminating
          (-0.1 total). Reward is never the sum of more than one of these three cases.
```

---

### `gymnasium.utils.env_checker.check_env()` — What it exercises on GridWorldEnv

```
tests/test_env.py: test_env_checker()
    │
    ▼
gymnasium.utils.env_checker.check_env(env, warn=True, skip_render_check=True)
    │
    ├── STATIC CHECKS (no env interaction)
    │   ├── env.action_space is a gymnasium.spaces.Space instance      → Discrete(4) ✓
    │   ├── env.observation_space is a gymnasium.spaces.Space instance → Box(11,) ✓
    │   └── warns if env.metadata / env.render_mode look inconsistent  → skipped (skip_render_check)
    │
    ├── check_reset_return_type(env)
    │   ├── calls env.reset(seed=0)                → GridWorldEnv.reset()
    │   ├── asserts return is a 2-tuple (obs, info)
    │   ├── asserts info is a dict
    │   └── asserts observation_space.contains(obs) → checks obs against our per-element
    │           Box bounds: [0,9] for position, [-1,1] for the 3x3 neighborhood
    │
    ├── check_reset_seed(env)  — determinism check
    │   ├── env.reset(seed=42) twice in a row
    │   └── asserts both calls produce an identical observation
    │           → exercises self.np_random being (re)seeded correctly by
    │             super().reset(seed=...), and _place_hazards() being
    │             deterministic given that seed
    │
    ├── check_step_return_types(env)
    │   ├── env.reset(), then env.step(env.action_space.sample()) several times
    │   │       → GridWorldEnv.step() with random actions 0-3
    │   ├── asserts return is a 5-tuple (obs, reward, terminated, truncated, info)
    │   ├── asserts observation_space.contains(obs)
    │   ├── asserts reward is a builtin float (not np.float32/np.float64)
    │   ├── asserts terminated and truncated are builtin bool (not np.bool_)
    │   └── asserts info is a dict
    │
    └── PASSES SILENTLY (return value None) if every assertion above holds;
        raises AssertionError/UserWarning on the first contract violation

[⚠️ SEAM] check_env's determinism check is why reset() must derive ALL randomness
          (hazard placement) from self.np_random, and nowhere from the global
          `random` module or an unseeded `np.random` call — a stray unseeded call
          would make check_reset_seed fail intermittently.
[⚠️ SEAM] skip_render_check=True is passed deliberately — render() has its own
          dedicated test (test_render_ansi) instead of relying on env_checker's
          generic render probing, which is stricter about render_mode plumbing
          than we need for a text-only 'ansi' mode.
```

---

## Phase 2: Baseline Evaluation Flow

### `evaluate_agent()` — Measuring any agent's performance

```
evaluation/run_baselines.py: main()
    │
    ├── env = GridWorldEnv()
    ├── agents = {"Random": RandomAgent(seed=0), "Greedy": GreedyAgent(seed=0),
    │             "Oracle": OracleAgent(seed=0)}
    │
    └── FOR name, agent in agents.items():
            │
            ▼
        evaluation/metrics.py: evaluate_agent(agent, env, n_episodes=200, seed_offset=0)
            │
            └── FOR episode_index in range(n_episodes):
                    │
                    ├── seed = seed_offset + episode_index         # same seed sequence
                    │       for every agent → identical hazard layouts across agents
                    ├── obs, info = env.reset(seed=seed)            → envs/gridworld.py
                    ├── total_reward = 0.0, steps = 0
                    │
                    ├── WHILE not (terminated or truncated):
                    │   │
                    │   ├── action = agent.act(obs, info)      # ← agent decides, see below
                    │   ├── obs, reward, terminated, truncated, info = env.step(action)
                    │   │       → envs/gridworld.py: GridWorldEnv.step()
                    │   ├── total_reward += float(reward)
                    │   └── steps += 1
                    │
                    └── record: episode_rewards.append(total_reward)
                                episode_steps.append(steps)
                                successes.append(terminated)

            └── return {
                    "mean_reward": float(np.mean(episode_rewards)),
                    "std_reward":  float(np.std(episode_rewards)),
                    "success_rate": float(np.mean(successes)),   # fraction terminated=True
                    "mean_steps": float(np.mean(episode_steps)),
                    "std_steps": float(np.std(episode_steps)),
                }

[⚠️ SEAM] agent.act(obs, info) interface must be consistent across ALL agents
          (structurally typed as evaluation/metrics.py::Agent Protocol)
          Same inputs, same output type (int). OracleAgent reads info["hazards"]
          and info["agent_pos"]; RandomAgent and GreedyAgent ignore info entirely.
[⚠️ SEAM] seed_offset must match across agents being compared — evaluate_agent()
          resets with seed_offset + episode_index every time, so two calls with
          the same (n_episodes, seed_offset) always replay the identical hazard
          sequence. run_baselines.py relies on this for a fair 3-way comparison.
```

---

### `agent.act(obs, info)` — Inside each baseline

```
RandomAgent.act(obs, info)
    └── return int(self._rng.integers(0, 4))     # obs, info completely ignored

GreedyAgent.act(obs, info)
    │
    ├── x, y = round(obs[0]), round(obs[1])        # decode position from obs, NOT info
    ├── FOR each of the 4 actions:
    │       compute (new_x, new_y) via the action's (dx, dy)
    │       compute Manhattan distance |9-new_x| + |9-new_y|
    ├── best_actions = every action achieving the minimum distance
    └── return random.choice(best_actions)          # ties broken uniformly at random
        [⚠️ SEAM] never checks obs[2:11] (hazard neighborhood) — a "best" action
                  that walks into a hazard or wall is taken anyway, by design

OracleAgent.act(obs, info)
    │
    ├── agent_pos = info["agent_pos"]                # exact int position, not obs floats
    ├── hazards   = info["hazards"]                   # full hazard set — privileged info
    ├── path = self._bfs_path(agent_pos, hazards)      # BFS over the 10x10 grid,
    │                                                    hazard cells excluded as neighbors
    ├── IF path is None or len(path) < 2:               # goal unreachable given hazards
    │       return self._greedy_fallback.act(obs, info)  # delegates to an internal GreedyAgent
    └── ELSE:
            next_pos = path[1]                          # first step of the shortest path
            return the action whose (dx, dy) == next_pos - agent_pos
```

---

## Phase 3: DQN Training Flow

### `agents/dqn.py` Internals — obs → act() → replay buffer → train_step() (implemented)

This section documents what's actually built right now: `QNetwork`,
`ReplayBuffer`, and `DQNAgent` in `agents/dqn.py`. The "Full Training Loop"
subsection below it is still a *plan* — `training/train.py` doesn't exist
yet (that's Prompt 6). Everything in this subsection is real, callable code.

```
caller: action = agent.act(obs)             # obs: np.ndarray shape (11,)
    │
    ▼
agents/dqn.py: DQNAgent.act(obs)
    │
    ├── IF np.random.rand() < self.epsilon:                    # EXPLORE
    │       action = np.random.randint(0, n_actions)
    ├── ELSE:                                                  # EXPLOIT
    │       obs_tensor = torch.as_tensor(obs).unsqueeze(0)      # shape (1, 11)
    │       WITH torch.no_grad():
    │           q_values = self.online_network(obs_tensor)      → QNetwork.forward()
    │                   │
    │                   ├── x = relu(fc1(x))    # (1,11)  -> (1,128)
    │                   ├── x = relu(fc2(x))    # (1,128) -> (1,128)
    │                   └── return fc3(x)       # (1,128) -> (1,4), no activation
    │       action = argmax(q_values, dim=1)
    │
    ├── self.epsilon = max(epsilon_end, self.epsilon * epsilon_decay)
    │       # decays on EVERY call, explore or exploit alike
    └── return action   (int ∈ {0,1,2,3})

caller: agent.replay_buffer.push(obs, action, reward, next_obs, done)
    │
    ▼
agents/dqn.py: ReplayBuffer.push(...)
    │
    ├── IF len(buffer) < capacity: append to all 5 parallel lists
    ├── ELSE: overwrite index self._pos in all 5 lists          # circular buffer
    └── self._pos = (self._pos + 1) % capacity

caller: loss = agent.train_step()
    │
    ▼
agents/dqn.py: DQNAgent.train_step()
    │
    ├── IF len(replay_buffer) < batch_size: return None          # not enough data yet
    │
    ├── obs, actions, rewards, next_obs, dones = replay_buffer.sample(batch_size)
    │       → ReplayBuffer.sample(): np.random.choice(len(buffer), batch_size,
    │         replace=False) → 5 CPU tensors, moved to self.device by train_step()
    │
    ├── WITH torch.no_grad():                                    # target net: NO gradient
    │   ├── next_q = self.target_network(next_obs).max(dim=1).values   # (B,)
    │   └── target = rewards + gamma * next_q * (1.0 - dones)          # ← BELLMAN EQUATION
    │           # dones=1.0 zeroes out the bootstrap term for terminal transitions
    │
    ├── current_q = self.online_network(obs)                     # (B, 4), WITH gradient
    │       .gather(1, actions.unsqueeze(1))                      # pick Q(s,a) for the
    │       .squeeze(1)                                            # action actually taken → (B,)
    │
    ├── loss = F.mse_loss(current_q, target)                      # scalar
    │
    ├── self.optimizer.zero_grad()
    ├── loss.backward()                                           # gradients flow ONLY
    │                                                              # through online_network
    ├── self.optimizer.step()
    │
    ├── self._train_step_count += 1
    ├── IF self._train_step_count % target_update_freq == 0:
    │       self.update_target()   → target_network.load_state_dict(online_network.state_dict())
    │       # HARD update: target becomes an exact, frozen copy of online
    │       # (see DECISION.md [PHASE-3-01] for why hard over soft/Polyak)
    │
    └── return float(loss.item())

[IN]  obs: np.ndarray (11,) for act(); nothing for train_step() (reads from replay_buffer)
[OUT] act() -> int; train_step() -> float | None
[⚠️ SEAM] target_network is in .eval() mode and is NEVER passed to the optimizer —
          only online_network.parameters() are registered with self.optimizer.
          If a future refactor accidentally optimizes target_network too, the
          Bellman target stops being a stable, lagging reference and DQN's
          core stability trick is silently broken.
[⚠️ SEAM] train_step() assumes obs/next_obs arrays already match obs_dim (11).
          There is no shape validation inside DQNAgent — a mismatched env
          observation space would fail inside QNetwork.forward()'s first
          nn.Linear, not with a clear error at the ReplayBuffer boundary.
```

**Test coverage — `tests/test_agent.py`: what each test exercises**

```
QNetwork.forward()
  test_qnetwork_output_shape        — batch of 8, shape (8,4) out, no NaNs
  test_qnetwork_single_obs          — batch of 1, shape (1,4) out (no batch-size-1 edge bug)

ReplayBuffer
  test_replay_buffer_push_and_len   — push() + __len__ agree for a partially-filled buffer
  test_replay_buffer_circular       — capacity=20, push 30 → len stays 20, not 30
                                        (exercises the self._pos wraparound overwrite path)
  test_replay_buffer_sample_shapes  — sample(32) → 5 tensors, each correct shape AND dtype
                                        (float32 for obs/next_obs/rewards/dones, int64 actions)

DQNAgent.act()
  test_dqn_agent_act_valid_action   — 100 calls against a real env obs, every action ∈ {0,1,2,3}
                                        (covers both the explore and exploit branches, since
                                        epsilon_start=1.0 means most of the 100 calls explore
                                        and later calls, post-decay, increasingly exploit)

DQNAgent.train_step()
  test_dqn_agent_act_returns_none_if_buffer_empty
                                     — buffer below batch_size → None, no crash, no phantom update
  test_dqn_agent_train_step_returns_float
                                     — buffer >= batch_size → finite float loss (not NaN/inf,
                                        which would signal an exploding Bellman target or a
                                        gradient computed through the wrong network)

DQNAgent.update_target()
  test_target_network_updates       — mutates online weights, asserts target is UNCHANGED
                                        before update_target(), then EQUAL after — directly
                                        verifies the hard-copy semantics [PHASE-3-01] relies on

DQNAgent.save() / load()
  test_save_and_load                — trains briefly (real env + train_step() calls, not just
                                        randomly-initialized weights), saves to tmp_path, loads
                                        into a fresh agent, asserts identical greedy (epsilon=0)
                                        action on the same observation — the only way this test
                                        can fail is if state_dict round-tripping silently drops
                                        or misaligns a layer's weights
```

Not covered here (deliberately, per the project structure): the full training loop
(`training/train.py`) is covered separately by `tests/test_training.py` (see the
Phase 4 section below), a different kind of test — a short but *real* end-to-end
run, not a unit test of an isolated component.

---

### Full Training Loop — `training/train.py` (implemented)

```
training/train.py: main(cfg)   [@hydra.main(config_path="../configs",
                                  config_name="dqn_default", version_base="1.3")]
    │
    ├── setup_logging()                       → training/utils.py: configures the root
    │                                            logger's format/level (Phase 4)
    ├── set_seed(cfg.seed)                    → training/utils.py: seeds random, numpy,
    │                                            torch (CPU + all CUDA devices)
    │
    ├── project_root = Path(__file__).resolve().parent.parent   # NOT get_original_cwd() —
    │                                                see DECISION.md [PHASE-4-01]: the
    │                                                original get_original_cwd() approach
    │                                                only works inside an active
    │                                                @hydra.main job, breaking testability
    ├── log_dir.mkdir(), model_dir.mkdir()
    ├── baselines = _load_baselines(project_root)   # logs/baselines.json "results" dict,
    │                                                  {} + logger.warning() if missing
    │
    ├── env = GridWorldEnv()        # training env
    ├── eval_env = GridWorldEnv()   # SEPARATE env, only ever used inside evaluate_agent()
    │
    ├── obs_space, action_space narrowed to Box/Discrete via isinstance asserts
    │       (env.observation_space/.action_space are statically typed as the generic
    │       gym.Space base class — narrowing is what makes .shape/.n mypy-clean)
    ├── agent = DQNAgent(                     → agents/dqn.py
    │       obs_dim=obs_space.shape[0],   # 11, read from the env, not hardcoded
    │       n_actions=action_space.n,               # 4, read from the env
    │       lr=cfg.agent.lr, gamma=cfg.agent.gamma,
    │       epsilon_start=cfg.agent.epsilon_start, epsilon_end=cfg.agent.epsilon_end,
    │       epsilon_decay=cfg.agent.epsilon_decay, batch_size=cfg.agent.batch_size,
    │       buffer_capacity=cfg.agent.buffer_capacity,
    │       target_update_freq=cfg.agent.target_update_freq,
    │       device="cuda" if available else "cpu",
    │   )
    ├── eval_adapter = _DQNEvalAdapter(agent)   # see [⚠️ SEAM] below
    ├── writer = SummaryWriter(log_dir / f"dqn_{timestamp}") IF cfg.logging.tensorboard
    ├── best_eval_mean_reward = -inf
    ├── obs, _ = env.reset(seed=cfg.seed)     # seed ONCE — every later env.reset() call
    │                                            (no seed arg) continues this same RNG
    │                                            stream, giving varied-but-reproducible
    │                                            hazard layouts across all 3000 episodes
    │
    └── FOR episode in range(1, cfg.n_episodes + 1):
            │
            ├── episode_reward = 0.0, episode_losses = [], episode_steps = 0
            │
            ├── WHILE not (terminated or truncated):
            │   │
            │   ├── action = agent.act(obs)             → agents/dqn.py: DQNAgent.act()
            │   │       (epsilon-greedy; epsilon decays on this call — see Phase 3
            │   │        "agents/dqn.py Internals" above for the full act() breakdown)
            │   │
            │   ├── next_obs, reward, terminated, truncated, _ = env.step(action)
            │   │
            │   ├── agent.replay_buffer.push(obs, action, reward, next_obs, terminated)
            │   │       # done = terminated ONLY, not (terminated or truncated) —
            │   │       # a truncated transition must still bootstrap off next_obs
            │   │       [⚠️ SEAM] see Phase 1 terminated-vs-truncated invariant
            │   ├── obs = next_obs
            │   ├── episode_reward += reward, episode_steps += 1
            │   │
            │   └── loss = agent.train_step()            → agents/dqn.py: DQNAgent.train_step()
            │           # returns None (no-op) until buffer has >= batch_size transitions;
            │           # internally hard-updates the target network every
            │           # target_update_freq CALLS TO ITSELF once training starts —
            │           # train.py does NOT call agent.update_target() separately
            │           # (see DECISION.md [PHASE-3-02] for why not)
            │           IF loss is not None: episode_losses.append(loss)
            │
            ├── IF writer: log train/episode_reward, train/epsilon, train/loss (mean of
            │       episode_losses, NaN if buffer wasn't ready all episode), train/steps
            │
            ├── IF episode % cfg.logging.eval_every == 0:      # every 500 episodes
            │   │
            │   ├── eval_results = evaluate_agent(eval_adapter, eval_env, n_episodes=100)
            │   │       → evaluation/metrics.py, exact same function Phase 2 used
            │   ├── logger.info(progress line: episode, eval_mean_reward, eval_success_rate, epsilon)
            │   │       # Phase 4: was print(), now logging — see DECISION.md [PHASE-4-01]
            │   ├── IF writer: log eval/mean_reward, eval/success_rate, and
            │   │       eval/baseline_<name>_{mean_reward,success_rate} for each of
            │   │       Random/Greedy/Oracle from `baselines`
            │   └── IF cfg.logging.save_best AND eval_results.mean_reward is a new best:
            │           agent.save(model_dir / "dqn_best.pt")   → agents/dqn.py: DQNAgent.save()
            │
            └── obs, _ = env.reset()   # next episode, continuing the seeded RNG stream

    ├── writer.close() IF writer
    ├── final_results = evaluate_agent(eval_adapter, eval_env, n_episodes=200)
    │       # 200 episodes here (not 100) to match logs/baselines.json's own episode
    │       # count for a fair final apples-to-apples comparison
    └── logger.info(_format_comparison_table(final_results, baselines))
            # Phase 4: table is built as ONE multi-line string, logged as ONE record —
            # logging each row separately would break the table's alignment with
            # interleaved timestamp/level prefixes. See DECISION.md [PHASE-4-01].

[⚠️ SEAM] evaluate_agent() calls every agent as agent.act(obs, info) (the Agent Protocol
          from evaluation/metrics.py), but DQNAgent.act() takes only obs (Phase 3 Prompt 5's
          signature). train.py bridges this with a local _DQNEvalAdapter class that wraps
          DQNAgent and ignores info — neither agents/dqn.py nor evaluation/metrics.py were
          changed to reconcile the two contracts.
[⚠️ SEAM] During evaluate_agent() calls, DQNAgent.act() is still epsilon-greedy at
          whatever epsilon has decayed to by that point in training — there is no
          "greedy-only" evaluation mode. Early checkpoints (episode 500) will show
          eval metrics polluted by residual exploration noise; this is expected, not
          a bug, and epsilon should be close to epsilon_end by later checkpoints given
          epsilon_decay=0.995 applied on every single act() call (including inside
          evaluation episodes, which also count against the decaying epsilon).
```

---

## Phase 4: Testing, Robustness & Code Quality

### `tests/test_training.py` — Integration test for the full training loop

Unlike `tests/test_agent.py` (unit tests for `QNetwork`/`ReplayBuffer`/`DQNAgent` in
isolation — see the "Test coverage" block under Phase 3), this is ONE integration
test that runs the real `training/train.py: main()` end to end, at a tiny scale:

```
tests/test_training.py: test_training_short_run(tmp_path)
    │
    ├── hydra.initialize(config_path="../configs", version_base="1.3")   # context manager
    ├── hydra.compose("dqn_default", overrides=[
    │       "n_episodes=50", "agent.buffer_capacity=500", "agent.batch_size=32",
    │       "logging.eval_every=25",
    │       f"logging.log_dir={(tmp_path/'logs').as_posix()}",       # POSIX-style to
    │       f"logging.model_dir={(tmp_path/'models').as_posix()}",   # avoid Windows
    │   ])                                                            # path parsing issues
    │       → cfg: DictConfig, identical shape to a real CLI-composed config
    │
    ├── train_main.__wrapped__(cfg)   # calls the RAW function behind @hydra.main,
    │       bypassing hydra.main's own argv/job-runner machinery — this is why
    │       training/train.py no longer uses get_original_cwd() (DECISION.md
    │       [PHASE-4-01]): that helper only works inside a job hydra.main itself
    │       started, and .__wrapped__() skips that entirely
    │       → runs the ACTUAL training/train.py: main() body: 50 real episodes,
    │         2 periodic evals (episode 25, 50) + 1 final 200-episode eval,
    │         writing into tmp_path/models and tmp_path/logs
    │
    ├── assert len(list((tmp_path/"models").glob("*.pt"))) >= 1
    │       # periodic eval always improves on -inf on its first call, so
    │       # save_best guarantees at least one checkpoint gets written
    └── assert len(list((tmp_path/"logs").rglob("events.out.tfevents*"))) >= 1
            # confirms SummaryWriter actually flushed a real TensorBoard file,
            # not just that writer.add_scalar() was called without error

[⚠️ SEAM] This test calls the real evaluate_agent() with n_episodes=100 (periodic)
          and n_episodes=200 (final) — those counts are hardcoded inside
          training/train.py's main(), not exposed via cfg, so this test's actual
          runtime is dominated by ~450 episode-equivalents of environment
          interaction, not just the 50 configured training episodes. Confirmed
          empirically to finish in ~16s total for the WHOLE test suite (30 tests),
          comfortably under the 60s budget for this test alone.
```

---

### `evaluation/eval.py` — Standalone CLI, end to end

```
shell: python -m evaluation.eval --model-path models/dqn_best.pt --n-episodes 100 [--render]
    │
    ▼
evaluation/eval.py: main()
    │
    ├── setup_logging()                        → training/utils.py, same format as train.py
    ├── args = parse_args()                     → argparse: --model-path (required),
    │                                              --n-episodes (default 100), --render (flag)
    │
    ├── env = GridWorldEnv()
    ├── obs_space, action_space narrowed to Box/Discrete (same pattern as train.py,
    │       duplicated rather than shared — see DECISION.md [PHASE-4-01] "What to Watch")
    ├── agent = _build_agent(obs_dim, n_actions)
    │       → DQNAgent constructed with epsilon_start=epsilon_end=0.0, epsilon_decay=1.0
    │         — always greedy, since this is inference-only. lr/gamma/batch_size/
    │         buffer_capacity/target_update_freq are set but never exercised:
    │         load() only touches network weights, train_step() is never called.
    │
    ├── agent.load(args.model_path)             → agents/dqn.py: DQNAgent.load()
    │       loads the state dict into online_network, then hard-syncs target_network
    ├── logger.info("Loaded checkpoint from %s", args.model_path)
    │
    ├── adapter = _DQNEvalAdapter(agent)         # same bridge pattern as train.py
    ├── results = evaluate_agent(adapter, env, n_episodes=args.n_episodes)
    │       → evaluation/metrics.py, the exact same function every phase has used
    ├── baselines = _load_baselines()            # reads logs/baselines.json directly
    │                                               (this script's own project-root-relative
    │                                               copy, not imported from train.py)
    ├── logger.info(_format_comparison_table(results, baselines))
    │       → same "DQN row appended after Random/Greedy/Oracle" table format
    │         used in run_baselines.py and train.py
    │
    └── IF args.render:
            _render_episodes(agent, n_episodes=3)
                │
                └── FOR episode in range(3):           # seeded 0, 1, 2 — reproducible
                        env = GridWorldEnv(render_mode="ansi")
                        obs, info = env.reset(seed=episode)
                        logger.info(initial grid: env.render())
                        WHILE not (terminated or truncated):
                            action = agent.act(obs)      # greedy (epsilon=0.0)
                            obs, reward, terminated, truncated, info = env.step(action)
                            logger.info(step N grid: env.render())
                        logger.info(episode summary: reward, steps, terminated)

[⚠️ SEAM] --model-path has no extension/architecture validation — passing a checkpoint
          saved from a QNetwork with a different obs_dim/n_actions than this script's
          GridWorldEnv() would fail inside DQNAgent.load()'s state_dict shape mismatch,
          not with a clear upfront error naming the mismatch.
[⚠️ SEAM] This script's _DQNEvalAdapter, _format_comparison_table, and _load_baselines
          are near-identical copies of the same helpers in training/train.py — see
          DECISION.md [PHASE-4-01] for why they're duplicated rather than shared, and
          when that tradeoff should be revisited.
```

---

### `.github/workflows/ci.yml` — What runs, in what order, and why

```
trigger: push OR pull_request → branch "main"
    │
    ▼
┌────────────────────┐
│ Job 1: lint         │   ruff check .  +  black --check .
│ (no deps needed)    │   — catches: style drift, unused imports, unformatted
└──────────┬──────────┘     code. Runs first and alone because it's the
           │                cheapest possible signal — fails in seconds,
           │                before paying for a single heavy dependency install.
           │ needs: lint (both branches below only start once lint passes)
           │
     ┌─────┴─────────────────────────────┐
     ▼                                    ▼
┌─────────────────────┐         ┌──────────────────────────┐
│ Job 2: typecheck     │         │ Job 3: test               │
│ pip install mypy     │         │ pip install torch          │
│   numpy gymnasium     │         │   --index-url .../cpu      │
│ (NO torch — fast)     │         │ pip install -e ".[dev]"    │
│                       │         │                            │
│ mypy agents/          │         │ pytest tests/test_env.py   │
│      training/        │         │   tests/test_agent.py      │
│      evaluation/      │         │   -m "not slow"             │
│      envs/            │         │   --cov=. --cov-report=     │
│      --ignore-missing-│         │     term-missing            │
│      imports          │         │   --cov-fail-under=80       │
│                       │         │                            │
│ — catches: type       │         │ — catches: real behavioral │
│ errors in the 3       │         │ regressions in env/agent/  │
│ non-torch-heavy dirs. │         │ evaluation logic, AND an   │
│ Torch-typed signatures│         │ overall coverage drop      │
│ (agents/dqn.py's      │         │ below 80% (see DECISION.md │
│ torch.Tensor/nn.Module)│         │ [PHASE-4-01] for why 80%). │
│ fall back to Any here │         │ EXCLUDES the slow          │
│ — see DECISION.md     │         │ integration test (below).  │
│ [PHASE-4-02].         │         │                            │
└───────────────────────┘         └────────────────────────────┘
     (runs in parallel — neither job depends on the other's output,
      only on lint having already passed)

[⚠️ SEAM] tests/test_training.py::test_training_short_run is marked @pytest.mark.slow
          and is NEVER run in CI (excluded by -m "not slow" in Job 3). It only runs
          locally, on demand (`pytest tests/test_training.py -v`). CI green does NOT
          mean the full training loop was exercised in that run — see DECISION.md
          [PHASE-4-02] for why (GitHub Actions free-tier runner variance vs. a test
          that drives ~450 episode-equivalents of real environment interaction).
[⚠️ SEAM] typecheck's mypy run is weaker than a local `mypy ...` run with torch
          actually installed — a torch-signature-only type error could pass CI
          while still being real. Local mypy (as run throughout Phase 4 this
          session) remains the authoritative check before merging torch-heavy
          changes (e.g. agents/dqn.py, agents/ppo_sb3.py in Phase 5).
```

---

## Phase 5: PPO + Hyperparameter Tuning Flow

### `agents/ppo_sb3.py` — `PPOAgent` internals

```
caller: agent = PPOAgent(env, cfg)                # cfg: Mapping with lr, n_steps,
    │                                                gamma, ent_coef, n_epochs
    ▼
agents/ppo_sb3.py: PPOAgent.__init__(env, cfg)
    │
    └── self.model = stable_baselines3.PPO(
            "MlpPolicy", env,
            learning_rate=cfg["lr"], n_steps=cfg["n_steps"], gamma=cfg["gamma"],
            ent_coef=cfg["ent_coef"], n_epochs=cfg["n_epochs"],
        )
        # SB3 auto-wraps a raw GridWorldEnv in a DummyVecEnv internally —
        # no manual vectorization needed for a single-env setup like this

caller: agent.train(total_timesteps=150_000)
    │
    ▼
PPOAgent.train(total_timesteps)
    │
    ├── callback = self._make_callback()
    │       IF wandb installed AND wandb.run is not None: return WandbCallback()
    │       ELSE: return None
    │       [⚠️ SEAM] "wandb initialized" means someone already called
    │                 wandb.init() BEFORE constructing/training this agent —
    │                 PPOAgent never calls wandb.init() itself
    └── self.model.learn(total_timesteps=total_timesteps, callback=callback)
            # SB3's own training loop: collect n_steps of rollout, compute GAE
            # advantages, run n_epochs of minibatch gradient updates on the
            # clipped surrogate objective, repeat until total_timesteps reached

caller: action = agent.act(obs, info)              # matches the Agent Protocol
    │                                                 DIRECTLY — no adapter needed,
    │                                                 unlike DQNAgent (see below)
    ▼
PPOAgent.act(obs, info)
    └── action, _ = self.model.predict(obs, deterministic=True)   # info UNUSED
        return int(action)

caller: results = agent.evaluate(env, n_episodes=100)
    └── return evaluate_agent(self, env, n_episodes=n_episodes)   # evaluation/metrics.py,
            # the exact same function every phase has used — PPOAgent IS the
            # `agent` argument directly, since .act(obs, info) already matches

[⚠️ SEAM] PPOAgent.act(obs, info) already matches the Agent Protocol natively —
          contrast with DQNAgent, which needs the separate DQNEvalAdapter
          (agents/dqn.py) because DQNAgent.act() only takes obs. Don't assume
          every agent in this project needs an adapter; check the actual
          signature first.
```

---

### `training/tune.py` — Optuna hyperparameter search

```
shell: python -m training.tune
    │
    ▼
training/tune.py: __main__ block
    │
    ├── setup_logging()
    └── result = run_tuning(n_trials=30)
            │
            ▼
        run_tuning(n_trials)
            │
            ├── study = optuna.create_study(direction="maximize")
            │
            └── study.optimize(objective, n_trials=30)
                    │
                    └── FOR trial in range(30):                    # Optuna drives this loop,
                            │                                        not our code directly
                            ▼
                        objective(trial, n_eval_episodes=50)
                            │
                            ├── cfg = {
                            │       "lr": trial.suggest_float("lr", 1e-5, 1e-3, log=True),
                            │       "n_steps": trial.suggest_categorical("n_steps",
                            │               [64, 128, 256, 512]),
                            │       "gamma": trial.suggest_float("gamma", 0.9, 0.999),
                            │       "ent_coef": trial.suggest_float("ent_coef",
                            │               1e-4, 0.1, log=True),
                            │       "n_epochs": trial.suggest_categorical("n_epochs",
                            │               [4, 8, 16]),
                            │   }
                            │       # HOW Optuna picks these values between trials:
                            │       # its TPE sampler models which regions of this 5D
                            │       # space produced high objective() returns in EARLIER
                            │       # trials, and increasingly concentrates new trials'
                            │       # suggest_*() calls there — this is why trial 25's
                            │       # cfg is informed by trials 0-24's results, unlike
                            │       # grid/random search where every trial is independent
                            │
                            ├── train_env = GridWorldEnv()
                            ├── agent = PPOAgent(train_env, cfg)
                            ├── agent.train(total_timesteps=50_000)   # TRIAL_TIMESTEPS —
                            │       # deliberately less than train_ppo.py's 150_000; see
                            │       # DECISION.md [PHASE-5-01] "search cheap, train expensive"
                            │
                            ├── eval_env = GridWorldEnv()             # separate from train_env,
                            │                                           same pattern as [PHASE-3-02]
                            ├── results = agent.evaluate(eval_env, n_episodes=50)
                            ├── logger.info(trial number, cfg, results)
                            └── return results["mean_reward"]
                                    # ← THIS is what Optuna is maximizing; everything
                                    #   above is invisible to Optuna, it only sees this
                                    #   one float per trial
            │
            ├── best_params = dict(study.best_params)   # the cfg dict from whichever
            │                                              trial returned the highest
            │                                              mean_reward
            ├── yaml.safe_dump(best_params) → configs/ppo_best.yaml
            └── return {**best_params, "best_value": study.best_value}

    ├── best_value = result.pop("best_value")
    └── logger.info(best params, best value)

[⚠️ SEAM] Each of the 30 trials trains an independent PPOAgent from scratch — nothing
          is carried over between trials except Optuna's own internal model of the
          search space. A "trial" is not a checkpoint or a warm-start.
[⚠️ SEAM] n_eval_episodes=50 (tune.py's objective) vs n_episodes=200 (train_ppo.py's
          final evaluation) — the tuning search itself uses a smaller, noisier eval
          budget than the final report, another instance of "search cheap" from
          DECISION.md [PHASE-5-01].
```

---

### `training/train_ppo.py` — Final PPO training + 5-way comparison

```
shell: python -m training.train_ppo
    │
    ▼
training/train_ppo.py: main()
    │
    ├── setup_logging()
    ├── cfg = _load_ppo_config()
    │       IF configs/ppo_best.yaml exists (written by tune.py): load it
    │       ELSE: logger.warning(...), fall back to DEFAULT_CFG (untuned,
    │             reasonable PPO defaults hardcoded in this file)
    ├── baselines = load_baselines(logs/baselines.json)   → evaluation/reporting.py,
    │                                                         same helper train.py/eval.py use
    │
    ├── train_env = GridWorldEnv()
    ├── agent = PPOAgent(train_env, cfg)
    ├── agent.train(total_timesteps=150_000)               # TOTAL_TIMESTEPS — the full
    │                                                          budget, unlike tune.py's 50_000
    │
    ├── eval_env = GridWorldEnv()
    ├── ppo_results = agent.evaluate(eval_env, n_episodes=200)
    ├── agent.save(models/ppo_best.zip)                     → agents/ppo_sb3.py: PPOAgent.save()
    │
    ├── dqn_results = _evaluate_dqn(GridWorldEnv())
    │       │
    │       ├── IF models/dqn_best.pt missing: logger.warning(...), return None
    │       │       (table degrades to 4 rows instead of crashing)
    │       └── ELSE:
    │               obs_dim, n_actions = infer_env_dims(env)   → evaluation/reporting.py
    │               dqn_agent = DQNAgent(obs_dim, n_actions, ...)  → agents/dqn.py
    │               dqn_agent.load(models/dqn_best.pt)
    │               adapter = DQNEvalAdapter(dqn_agent)          → agents/dqn.py
    │               return evaluate_agent(adapter, env, n_episodes=200)
    │                   # SAME 200-episode count as PPO's own eval above — apples-to-apples
    │
    ├── all_results = {**baselines}              # Random, Greedy, Oracle
    ├── IF dqn_results: all_results["DQN"] = dqn_results
    ├── all_results["PPO"] = ppo_results
    └── logger.info(format_comparison_table(all_results))
            # → evaluation/reporting.py — prints Random / Greedy / Oracle / DQN / PPO

[⚠️ SEAM] _evaluate_dqn() constructs a NEW GridWorldEnv() as its own dedicated env
          (not eval_env) — DQN and PPO are evaluated on separate env instances, each
          internally re-seeded per-episode by evaluate_agent() (seed_offset=0 default),
          so both agents see the identical sequence of hazard layouts even though they
          never share an env object.
[⚠️ SEAM] configs/ppo_best.yaml is produced by training/tune.py and consumed here —
          if tune.py has never been run, this script silently trains on untuned
          DEFAULT_CFG rather than failing. Check the log for the "not found" warning
          if PPO's results look worse than expected.
```

---

## Phase 6: Reproducibility Flow

### What metadata travels with each checkpoint

```
DQNAgent.save(path)                          → agents/dqn.py
    │
    └── torch.save({
            "weights": self.online_network.state_dict(),   # the actual model
            "commit": get_git_hash(),                        → utils/git_utils.py:
            │                                                   `git rev-parse --short HEAD`,
            │                                                   run in the project root
            "config": self.cfg_dict,                         # plain dict, e.g. Hydra's
        }, path)                                              # cfg converted via
                                                                # OmegaConf.to_container()
        # ONE file, ONE dict — DQN's whole checkpoint IS its own provenance record

PPOAgent.save(path)                          → agents/ppo_sb3.py
    │
    ├── self.model.save(path)                # SB3 owns this format (a .zip) —
    │                                           NOT touched or reinterpreted
    └── json.dump({
            "commit": get_git_hash(),          → utils/git_utils.py, same helper
            "config": self.cfg_dict,          # the {"lr", "n_steps", "gamma",
        }, path + ".meta.json")               #  "ent_coef", "n_epochs"} dict passed
                                                # to PPOAgent.__init__
        # TWO files: models/ppo_best.zip (SB3's own format, untouched)
        #          + models/ppo_best.zip.meta.json (provenance sidecar)

[⚠️ SEAM] DQN embeds provenance IN the checkpoint; PPO writes it ALONGSIDE the
          checkpoint as a sidecar file. Different mechanisms, same two facts
          captured (commit + config) — because SB3's PPO.save()/PPO.load()
          own their own archive format end to end, and reaching into that
          format to inject extra keys would be far more fragile than writing
          one small separate JSON file next to it.

DQNAgent.load(path)                          → agents/dqn.py (backward-compatible,
    │                                            fixed same session as the format change —
    │                                            see DECISION.md [PHASE-6-01])
    ├── checkpoint = torch.load(path, weights_only=False)
    ├── IF isinstance(checkpoint, dict) AND "weights" in checkpoint:      # current format
    │       state_dict = checkpoint["weights"]
    │       commit = checkpoint.get("commit", "unknown")
    └── ELSE:                                                             # legacy format —
            state_dict = checkpoint                                       # checkpoint IS
            commit = "unknown (legacy checkpoint)"                        # the state_dict

    self.online_network.load_state_dict(state_dict)
    self.update_target()
    logger.info("Loaded checkpoint from %s (trained at commit %s)", path, commit)

[⚠️ SEAM] models/dqn_best.pt and models/ppo_best.zip (Phases 3/5) were regenerated
          under the current format this session — the legacy branch above is only
          exercised by design/code-review at the moment, since no genuinely
          pre-Phase-6 checkpoint remains on disk to load through it. If you ever
          find one (e.g. from an old backup), it will still load correctly, just
          logging "unknown (legacy checkpoint)" instead of a real commit hash.
```

---

### `scripts/reproduce.py` — end to end

```
shell: python -m scripts.reproduce --run-dir outputs/2026-09-16/12-34-56
    │
    ▼
scripts/reproduce.py: main()
    │
    ├── setup_logging()
    ├── run_dir = Path(args.run_dir).resolve()
    │
    ├── config_path = run_dir / ".hydra" / "config.yaml"
    │       # Hydra writes this automatically for every REAL @hydra.main
    │       # invocation (python -m training.train ...), regardless of
    │       # hydra.job.chdir — it's the run's fully-composed config,
    │       # defaults + CLI overrides already merged
    │   IF missing: logger.warning(...), cfg = {}    # degrades gracefully,
    │                                                   doesn't crash
    │   ELSE: cfg = yaml.safe_load(config_path)
    │
    ├── checkpoint_path = _find_checkpoint(run_dir)
    │       looks in run_dir/models/*.pt first, then run_dir/**/*.pt
    │   IF none found: logger.warning(...), trained_commit = "unknown"
    │   ELSE:
    │       checkpoint = torch.load(checkpoint_path, weights_only=False)
    │       trained_commit = checkpoint.get("commit", "unknown")
    │           # reads the SAME "commit" key DQNAgent.save() writes above
    │
    ├── current_commit = get_git_hash()             → utils/git_utils.py,
    │                                                   same helper, run against
    │                                                   THIS invocation's HEAD
    ├── flat_cfg = _flatten_config(cfg)
    │       {"agent": {"lr": 0.001}} -> {"agent.lr": 0.001}   # matches Hydra's
    │                                                            own override syntax
    ├── overrides = "agent.lr=0.001 agent.gamma=0.99 ..."      # space-joined
    │                                                            key=value pairs
    │
    ├── logger.info(report):
    │       "Git commit: abc1234"
    │       "Config used:"
    │       "  agent.lr: 0.001"
    │       "  agent.gamma: 0.99"
    │       ...
    │       "To reproduce: python -m training.train agent.lr=0.001 agent.gamma=0.99 ..."
    │
    └── IF trained_commit != "unknown" AND current_commit != "unknown"
           AND trained_commit != current_commit:
               logger.warning("WARNING: current HEAD is %s, model was trained at %s",
                               current_commit, trained_commit)

[⚠️ SEAM] This script targets training/train.py specifically — it's the only
          @hydra.main entry point in the project, hence the only one with a
          real .hydra/config.yaml to read. training/train_ppo.py has no
          Hydra output directory at all (it's a plain CLI script); its
          provenance lives in models/ppo_best.zip.meta.json instead, which
          this script does not read.
[⚠️ SEAM] "python -m training.train" (real CLI invocation, going through
          hydra.main's actual job-runner) DOES write outputs/<date>/<time>/
          .hydra/config.yaml. "hydra.compose() + main.__wrapped__(cfg)"
          (the pattern tests/test_training.py uses, DECISION.md [PHASE-4-01])
          does NOT — it bypasses that machinery entirely. reproduce.py only
          has something to read after a real CLI run, never after a test run.
```

---

## Phase 7: Serving Flow

### `scripts/export_onnx.py` — Producing the artifact `serve.py` depends on

```
shell: python -m scripts.export_onnx
    │
    ▼
_load_agent()                                   → agents/dqn.py: DQNAgent(...).load()
    │   constructs a DQNAgent shell (epsilon=0, inference-only) and loads
    │   models/dqn_best.pt through the SAME dual-format loader Phase 6
    │   built (DECISION.md [PHASE-6-01]) — logs "trained at commit %s"
    ▼
_build_export_network(agent)                    → fresh QNetwork, agent's
    │                                               online_network.state_dict()
    │                                               copied in, .eval() mode
    ▼
export_to_onnx(network, models/dqn_policy.onnx)
    │
    └── torch.onnx.export(network, dummy_input=(1,11), dynamo=False, ...)
            # dynamo=False forces the legacy TorchScript-based exporter —
            # this torch version's NEW default ("dynamo") exporter doesn't
            # support dynamic_axes, silently changes opset_version, and
            # crashed on an unrelated Windows console encoding bug. See
            # DECISION.md [PHASE-7-02].
    ▼
verify_onnx(network, models/dqn_policy.onnx)
    │
    ├── torch_output = network(dummy_input)                    # PyTorch
    ├── onnx_output = onnxruntime.InferenceSession(...).run(...)  # ONNX
    └── max_diff = max(abs(torch_output - onnx_output))
            assert max_diff < 1e-5   # measured this session: 9.54e-07
```

---

### `scripts/serve.py` — Startup sequence (`lifespan`)

```
shell: uvicorn scripts.serve:app --host 0.0.0.0 --port 8000
    │
    ▼
scripts/serve.py: lifespan(app)   [async context manager, runs once at startup]
    │
    ├── app.state.start_time = time.monotonic()             # for /health uptime
    ├── app.state.onnx_session = ort.InferenceSession(models/dqn_policy.onnx)
    │       # loaded ONCE here, NOT per request — every /act call reuses this
    ├── app.state.fallback_agent = GreedyAgent()             → evaluation/baselines.py
    │       # needs no loaded model, no privileged state — always available
    ├── app.state.baselines = load_baselines(logs/baselines.json)
    │       → evaluation/reporting.py, same helper every other script uses
    └── app.state.commit = _load_commit(models/dqn_best.pt)
            # reads the "commit" key straight from the checkpoint dict —
            # same provenance DECISION.md [PHASE-6-01] added, now surfaced
            # over HTTP via /health and every /act response's model_version
    │
    yield   # app now serving requests
    │
    └── [on shutdown] logger.info("Shutting down")
```

---

### `POST /act` — Inference in production (Phase 8: rate-limited + instrumented)

```
HTTP Client: POST /act {"observation": [0.0, 0.0, ..., 1.0]}   # 11 floats
    │
    ▼
SlowAPIMiddleware                                    ← Phase 8, see the dedicated
    │                                                   "Phase 8" section below for
    │  key = get_remote_address(request)                 exactly where this middleware
    │  IF > 100 requests from `key` in the last 60s:      sits in the pipeline
    │      → _rate_limit_handler → 429 {"detail": "Rate limit exceeded"}
    │        act() NEVER RUNS, no metrics recorded for this request
    │  ELSE: continue ↓
    │
    ▼
Pydantic: ObservationRequest.observation validated BEFORE act()'s body runs
    ├── _validate_length: must be exactly 11 values
    └── _validate_range:  each value in [-1.0, 10.0]
    [any failure here → FastAPI returns 422 automatically, act() body never runs,
     no metrics recorded for this request either]
    │
    ▼
scripts/serve.py: act(payload, request, response)
    │
    ├── start_time = time.perf_counter()               ← Phase 8: for REQUEST_LATENCY
    ├── obs_batch = np.array([payload.observation], dtype=np.float32)  # shape (1, 11)
    ├── status = "ok"
    │
    ├── TRY:
    │   ├── q_values_out = state.onnx_session.run(["q_values"], {"obs": obs_batch})[0]
    │   ├── IF q_values_out.shape != (1, 4):             ← Phase 8 Task 3: extra
    │   │       logger.warning("ONNX output shape mismatch: ...")   validation layer
    │   │       raise ValueError(...)                     # falls through to EXCEPT below
    │   ├── action = int(np.argmax(q_values_out[0]))
    │   └── q_values = [float(v) for v in q_values_out[0]]           # 4 floats
    │
    ├── EXCEPT Exception:                              # ← FALLBACK PATH
    │   ├── logger.error("ONNX inference failed...", exc_info=True)  # full traceback logged
    │   ├── INFERENCE_ERRORS.inc()                       ← Phase 8 metric
    │   ├── action = state.fallback_agent.act(obs_array, {})  → GreedyAgent.act()
    │   │       # ignores info, decodes position from obs[0:2], heads toward
    │   │       # goal — see [PHASE-2-01] for its 89.5% baseline success rate
    │   ├── q_values = []                              # no real Q-values exist here
    │   ├── response.headers["X-Fallback"] = "true"     # caller can detect degraded mode
    │   └── status = "fallback"
    │
    ├── REQUEST_LATENCY.observe(time.perf_counter() - start_time)   ← Phase 8: records
    │                                                                   EITHER outcome
    ├── REQUEST_COUNT.labels(endpoint="/act", status=status).inc()  ← Phase 8: status is
    │                                                                   "ok" or "fallback"
    └── return ActionResponse(action=action, q_values=q_values, model_version=state.commit)

[⚠️ SEAM] ONNX model input/output names ("obs"/"q_values") must match what
          export_onnx.py used in input_names=/output_names= — a mismatch
          here raises inside the try block and silently triggers the
          fallback path rather than a clear startup-time error.
[⚠️ SEAM] ONNX model is loaded ONCE at startup (lifespan), not per request —
          stored in app.state.onnx_session. A corrupted or stale
          models/dqn_policy.onnx is only caught at the NEXT process restart,
          not by re-reading the file on each request.
[⚠️ SEAM] The fallback path returns q_values=[] (empty), not zeros or nulls —
          ActionResponse.q_values is still a valid list[float], just length 0
          instead of 4. A caller that blindly indexes q_values[action] without
          checking length (or the X-Fallback header) will crash on fallback
          responses specifically.
[⚠️ SEAM] Requests rejected by the rate limiter (429) or by Pydantic (422)
          are invisible to REQUEST_COUNT/REQUEST_LATENCY/INFERENCE_ERRORS —
          those metrics only see requests that reach act()'s body. A spike
          in 429s/422s at the HTTP-server access-log level would NOT show
          up in /metrics at all; don't rely on Prometheus alone to catch it.
```

---

### `GET /health` and `GET /baselines`

```
GET /health
    ├── REQUEST_COUNT.labels(endpoint="/health", status="ok").inc()   ← Phase 8 metric
    │       # always "ok" — this handler has no failure path of its own to report
    └── return {
            "status": "ok",
            "model": "dqn",
            "commit": state.commit,                    # same value as model_version above
            "uptime_seconds": time.monotonic() - state.start_time,
        }
        # cheap, no inference, no file I/O — safe for frequent liveness/readiness probes,
        # and NOT rate-limited (no @limiter.limit on this route)

GET /baselines
    └── return state.baselines    # the exact logs/baselines.json "results" dict,
                                   # loaded once at startup, never re-read per request
                                   # [not instrumented with REQUEST_COUNT — see
                                   #  DECISION.md [PHASE-8-01] for what's covered and why]
```

---

## Phase 8: Monitoring Flow

### Where the rate limiter sits in the request pipeline

```
Incoming HTTP request
    │
    ▼
[Starlette/FastAPI middleware stack — outermost to innermost]
    │
    ├── SlowAPIMiddleware                    ← registered via app.add_middleware(...)
    │       Does NOT itself reject requests — slowapi's actual design splits the
    │       work: the MIDDLEWARE resets/tracks internal state per request, while
    │       the per-route @limiter.limit(...) DECORATOR is what actually raises
    │       RateLimitExceeded when a route's specific limit is breached.
    │
    ▼
FastAPI's routing layer
    │   dispatches to the matched path operation function (act / health / baselines)
    │
    ▼
IF the matched route is decorated with @limiter.limit("100/minute")   [only /act is]:
    │
    ├── key = get_remote_address(request)             # the client's IP
    ├── check: has `key` made > 100 requests to THIS route in the trailing 60s?
    │
    ├── YES → raise RateLimitExceeded
    │           │
    │           ▼
    │       app.add_exception_handler(RateLimitExceeded, _rate_limit_handler)
    │           │   registered on `app` directly (not per-route) — catches the
    │           │   exception regardless of which route raised it
    │           ▼
    │       return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded"})
    │           # act()'s body NEVER RUNS — no ONNX inference, no fallback logic,
    │           # no REQUEST_COUNT/REQUEST_LATENCY/INFERENCE_ERRORS recorded
    │
    └── NO → proceed into the route's actual body (see "POST /act" above)

/health, /baselines, /metrics: NO @limiter.limit decorator → unaffected,
    unlimited request rate (deliberate — see DECISION.md [PHASE-8-01]:
    health checks and metrics scraping must never be rate-limited, or a
    monitoring system itself becomes a source of false "service is down"
    alerts)

[⚠️ SEAM] This was the exact site of a real bug found this session: applying
          @limiter.limit(...) to act() broke Pydantic body parsing entirely
          (a valid request returned 422) because of a PEP 563 / functools.wraps
          interaction — see DECISION.md [PHASE-8-01] "Implementation note" for
          the full diagnosis. Fixed by removing `from __future__ import
          annotations` from scripts/serve.py specifically.
[⚠️ SEAM] slowapi's rate-limit state is in-memory, per-process. Running
          multiple replicas means each one independently allows 100/minute —
          the EFFECTIVE limit scales with replica count, not a shared 100/minute
          total. See DECISION.md [PHASE-8-01] "Tradeoffs Accepted".
```

---

### Metrics collection path — from request to `GET /metrics`

```
Every /act request (that isn't rejected by the rate limiter or Pydantic)
    │
    ├── REQUEST_LATENCY.observe(elapsed_seconds)     → increments the correct
    │       bucket counter (le="0.001", le="0.005", ..., le="+Inf") for
    │       whichever bucket elapsed_seconds falls into, AND the running
    │       _sum and _count — this is ALL client-side state update, no I/O,
    │       no network call — Prometheus's client library just increments
    │       in-process counters
    │
    └── REQUEST_COUNT.labels(endpoint="/act", status="ok"|"fallback").inc()
            → increments one label-combination's counter

Every /health request
    └── REQUEST_COUNT.labels(endpoint="/health", status="ok").inc()

[Meanwhile, independently, whenever a Prometheus server — or a human via curl —
 scrapes the service:]

GET /metrics
    │
    ▼
prometheus_client.make_asgi_app(registry=REGISTRY)     # mounted at app startup,
    │                                                     NOT a route function
    │                                                     serve.py wrote itself
    └── reads the CURRENT in-memory state of every Counter/Histogram
        registered against REGISTRY (REQUEST_COUNT, REQUEST_LATENCY,
        INFERENCE_ERRORS — all three self-register at import time, simply by
        being constructed as module-level Counter(...)/Histogram(...) objects)
        and serializes it to Prometheus's plaintext exposition format

[⚠️ SEAM] Metrics are IN-MEMORY and reset to zero on every process restart —
          there is no persistence. A Prometheus SERVER scraping periodically
          and storing the time series externally is what makes them durable;
          this service itself remembers nothing across restarts.
[⚠️ SEAM] /metrics has no rate limit and is mounted as a sub-application
          (app.mount(...)), not a route — it bypasses FastAPI's normal
          per-route decorator mechanism entirely, so @limiter.limit(...)
          could not be applied to it even if that were desired.
```

---

## 🔴 Currently Modifying

**Phase 9 — Project complete. All phases implemented and documented.**

*Update this section at the start of every Claude Code session.*

---

## Invariants — Things That Must Always Be True

These are the contracts that glue the system together. If any breaks, the system breaks.

1. **`agent.act(obs, info) → int`** — Every agent (Random, Greedy, Oracle, DQN, PPO) must implement this exact signature. No exceptions.

2. **`obs.shape == (11,)`** — Observation is always an 11-float numpy array. If you change the env, update every downstream consumer.

3. **`env.step()` returns 5 values** — `(obs, reward, terminated, truncated, info)`. Not 4 (old gym style).

4. **`terminated=True` means the agent reached the goal** — `truncated=True` means timeout. Never conflate them — they affect value estimation differently.

5. **Model checkpoints include config** — A saved model is only useful if we know what config trained it. Always save config alongside weights.

---

## Dependency Graph (Imports)

Updated for Phase 6 — this section had drifted from reality (referencing
`scripts/train.py`/`scripts/eval.py`/`scripts/serve.py`, paths that don't
match the actual project layout) since the original project scaffold;
corrected to the real module paths, then corrected again the same session
once `utils/git_utils.py` replaced `training/utils.py` as the home for
`get_git_hash()` (see DECISION.md [PHASE-6-01] "layering fix").

```
utils/git_utils.py           [leaf module — imports nothing from this project]
    └── get_git_hash()

training/train.py            [@hydra.main entry point]
    ├── imports agents/dqn.py            (DQNAgent, DQNEvalAdapter)
    ├── imports envs/gridworld.py        (GridWorldEnv)
    ├── imports evaluation/metrics.py    (evaluate_agent)
    ├── imports evaluation/reporting.py  (format_comparison_table, infer_env_dims,
    │                                      load_baselines)
    ├── imports training/utils.py        (set_seed, setup_logging)
    └── imports utils/git_utils.py       (get_git_hash)

training/tune.py             [plain CLI, no Hydra]
    ├── imports agents/ppo_sb3.py        (PPOAgent)
    ├── imports envs/gridworld.py
    └── imports training/utils.py        (setup_logging)

training/train_ppo.py        [plain CLI, no Hydra]
    ├── imports agents/dqn.py            (DQNAgent, DQNEvalAdapter — for the DQN
    │                                      comparison row)
    ├── imports agents/ppo_sb3.py        (PPOAgent)
    ├── imports envs/gridworld.py
    ├── imports evaluation/metrics.py
    ├── imports evaluation/reporting.py
    ├── imports training/utils.py        (setup_logging)
    └── imports utils/git_utils.py       (get_git_hash)

evaluation/eval.py           [plain CLI]
    ├── imports agents/dqn.py            (DQNAgent, DQNEvalAdapter)
    ├── imports envs/gridworld.py
    ├── imports evaluation/metrics.py
    ├── imports evaluation/reporting.py
    └── imports training/utils.py        (setup_logging)

scripts/reproduce.py         [plain CLI, Phase 6]
    ├── imports training/utils.py        (setup_logging)
    └── imports utils/git_utils.py       (get_git_hash)
            # deliberately does NOT import agents/ or envs/ — it only reads
            # a .hydra/config.yaml and peeks at a checkpoint's "commit" key
            # via torch.load(), it never constructs an agent or env

agents/dqn.py
    └── imports utils/git_utils.py       (get_git_hash, used inside save())

agents/ppo_sb3.py
    ├── imports envs/gridworld.py, evaluation/metrics.py
    └── imports utils/git_utils.py       (get_git_hash, used inside save())

[✅ RESOLVED, Phase 6 cleanup] agents/dqn.py and agents/ppo_sb3.py previously
    imported get_git_hash() from training/utils.py, inverting the "clean"
    direction (training/ → agents/, not the reverse). Fixed by moving
    get_git_hash() into a new utils/ package — utils/git_utils.py is a leaf
    module (imports nothing from this project), so both agents/ and
    training/ can depend on it without either depending on the other. See
    DECISION.md [PHASE-6-01] "layering fix".

scripts/serve.py             [Phase 7 — not yet built]
    ├── will import fastapi, pydantic
    ├── will load an ONNX-exported model (no PyTorch dependency at runtime)
    └── will import evaluation/baselines.py (for the GreedyAgent fallback)
```

---

*Last updated: 2026-09-16 — Phase 9: project complete, all phases implemented and documented*  
*Flow diagrams are added/updated after each phase*
