# QUIZ.md — Knowledge Verification Protocol

> **The Rule:** Before accepting any major change to the codebase, you must pass the quiz for that change.  
> Documentation supports your understanding. It does not replace it.  
> If you cannot explain what the code does in your own words, you are not ready to accept it.

---

## How Quizzes Work

1. After a significant Claude Code session, ask Claude: **"Quiz me on the changes from this session"**
2. Claude will ask you 3-5 questions about the code that was just written
3. Answer in your **own words** — no copy-pasting from the code or docs
4. If you get something wrong, Claude explains it and you try again
5. Only after passing the quiz do you `git commit` the changes

### The Standard Prompt to Trigger a Quiz
```
"Quiz me on everything we built in this session. 
Ask me 4 questions — one conceptual, one about the code structure, 
one about a specific function's logic, and one 'what happens if' scenario. 
Don't accept vague answers — push back if I'm not precise enough."
```

---

## Quiz Question Bank by Phase

### Phase 0 — Scaffold & Tooling

**Q1 (Conceptual):** What does `pyproject.toml` do that a plain `requirements.txt` cannot?  
*Good answer includes:* package metadata, build system declaration, separate dev/prod deps, tool configs in one file

**Q2 (Code Structure):** Why do we have separate folders for `agents/`, `envs/`, and `training/`?  
*Good answer includes:* separation of concerns, testability, swappable components (any agent in any env), not mixing "what the world does" with "what the agent does"

**Q3 (Specific Logic):** What does `pre-commit` do when you run `git commit`?  
*Good answer includes:* runs hooks before commit is recorded, fails the commit if any hook fails, ensures no bad code enters the repo

**Q4 (What If):** What happens if you add a new Python file with no type hints and run `mypy` in strict mode?  
*Good answer includes:* mypy errors out, CI fails, the commit is blocked by the pre-commit hook

---

### Phase 1 — Custom Environment

**Q1 (Conceptual):** Why does Gymnasium require `observation_space` and `action_space` to be declared explicitly?  
*Good answer includes:* type checking at init, enables wrappers to work automatically, SB3 reads it to build the neural network, env_checker validates shapes

**Q2 (Code Structure):** Trace what happens when `env.step(action=2)` is called. What does each part of your env do?  
*Good answer includes:* action decoded to delta, new pos computed, collision checked, reward calculated, termination checked, obs built from _get_obs(), all 5 values returned

**Q3 (Specific Logic):** Why does the 3x3 neighborhood observation return `-1.0` for out-of-bounds cells?  
*Good answer includes:* distinguishes "no hazard" (0.0) from "wall/boundary" (-1.0), agent can learn edges of the grid from observation alone

**Q4 (What If):** What happens if you forget to reset `self.step_count = 0` in `reset()`?  
*Good answer includes:* step count carries over between episodes, episode terminates immediately (or after very few steps) in all subsequent episodes, training breaks silently

---

### Phase 2 — Baselines

**Q1 (Conceptual):** Why do we implement baselines *before* training the RL agent?  
*Good answer includes:* establishes a floor, "beating random" is the minimum bar, "beating greedy" means the agent learned something non-trivial, "beating oracle" means near-optimal policy, can't know if results are good without comparison

**Q2 (Code Structure):** Why does `OracleAgent` use BFS instead of A*?  
*Good answer includes:* grid is unweighted (uniform step cost), BFS finds shortest path in unweighted graph, A* adds complexity with no benefit here; OR: candidate should be able to explain why they chose BFS or A* if different

**Q3 (Specific Logic):** What is `success_rate` measuring and why isn't `mean_reward` alone sufficient?  
*Good answer includes:* success_rate = fraction of episodes where agent reached goal (terminated=True), mean_reward can be high even if agent never reaches goal (if it avoids hazards well), or low even with many successes (if it takes long paths)

**Q4 (What If):** If the GreedyAgent gets a higher success_rate than the OracleAgent in your tests, what's wrong?  
*Good answer includes:* oracle must always find path if one exists (BFS is complete), greedy can get stuck in local minima, if oracle underperforms: BFS implementation is buggy, check if hazards block all paths (environment bug), or oracle isn't using real hazard positions

---

### Phase 3 — DQN Training

**Q1 (Conceptual):** Explain the Bellman equation in one sentence, in your own words.  
*Good answer includes:* the value of a state equals the immediate reward plus the discounted value of the best next state — connects present reward to future reward

**Q2 (Code Structure):** Why does DQN have two networks (online and target) instead of one?  
*Good answer includes:* using the same network to both predict and compute targets causes the targets to shift every update (moving target problem), leading to instability or divergence; target network is frozen for N steps, giving stable targets

**Q3 (Specific Logic):** Walk me through `train_step()`. What does each line do?  
*Good answer includes:* sample batch, compute next_q with target network (no grad), compute Bellman target, compute current_q from online network, MSE loss between them, backprop, step optimizer

**Q4 (What If):** What happens if you set `epsilon = 0.0` from the start of training?  
*Good answer includes:* agent always exploits, never explores, gets stuck at whatever the randomly initialized network prefers, may never discover the goal, training fails

**Q5 (What If):** What happens if `target_update_freq` is set to 1 (update every step)?  
*Good answer includes:* target network = online network at all times, no stabilization benefit, effectively the same as using one network, may cause oscillation or divergence

---

### Phase 4 — Testing & Code Quality

**Q1 (Conceptual):** What's the difference between a unit test and an integration test in this codebase?  
*Good answer includes:* unit test = tests one function/class in isolation (QNetwork output shape), integration test = tests multiple components working together (a full training run completes without error)

**Q2 (Code Structure):** Why do we use Python's `logging` module instead of `print()`?  
*Good answer includes:* log levels (DEBUG/INFO/WARNING/ERROR) allow filtering, logs can be redirected to files/monitoring systems, timestamps and source included automatically, can disable debug logs in production without changing code

**Q3 (Specific Logic):** What does `mypy` catch that unit tests might miss?  
*Good answer includes:* type errors before runtime, passing wrong type to a function, function returning None when float expected, these are caught statically (before running)

**Q4 (What If):** What happens if the CI pipeline has no test coverage requirement?  
*Good answer includes:* can merge code with zero tests, coverage slowly erodes, bugs introduced without detection, technical debt compounds

---

### Phase 5 — PPO & Hyperparameter Tuning

**Q1 (Conceptual):** What is the fundamental algorithmic difference between DQN and PPO?  
*Good answer includes:* DQN is off-policy value-based (learns Q-values, derives policy from them, uses replay buffer), PPO is on-policy policy gradient (directly optimizes policy, uses only recent experience, no replay buffer)

**Q2 (Code Structure):** What does the entropy term in PPO's loss function do?  
*Good answer includes:* encourages exploration by penalizing overconfident action distributions, prevents premature convergence to a suboptimal deterministic policy

**Q3 (Specific Logic):** What does Optuna's TPE sampler do differently from random search?  
*Good answer includes:* learns from previous trials which hyperparameter regions gave good results, models the distribution of good vs bad configs, samples more from promising regions (exploitation) while still exploring

**Q4 (What If):** If Optuna's best config from 30 trials performs worse than your manually chosen config, what could explain it?  
*Good answer includes:* 30 trials may be too few for the search space size, training budget per trial too short to see real differences, search space doesn't include the right range, overfitting to the validation episodes in the objective function

---

### Phase 7 — Deployment & Serving

**Q1 (Conceptual):** Why export to ONNX instead of serving the raw PyTorch model?  
*Good answer includes:* faster inference (onnxruntime ~3x faster for small models), no PyTorch dependency in production, framework-agnostic, can deploy to edge without GPU

**Q2 (Code Structure):** Walk me through what happens from `POST /act` to the response.  
*Good answer includes:* Pydantic validates input, numpy array constructed, onnx_session.run() called, argmax for action, fallback if error, JSON response returned

**Q3 (Specific Logic):** Why is the ONNX session loaded once at startup instead of per request?  
*Good answer includes:* model loading is slow (file I/O, graph optimization), per-request loading would make latency unacceptable, stateless inference session is safe to reuse

**Q4 (What If):** The `/act` endpoint starts returning 500 errors in production. Walk me through how you'd debug it.  
*Good answer includes:* check /health endpoint first, look at Prometheus error rate metric, check application logs for ERROR level entries, check if ONNX model file exists/readable, verify input shapes match what model expects, check fallback is triggering

---

### Phase 8 — Monitoring & Hardening

**Q1 (Conceptual):** What is p95 latency and why is it more meaningful than mean latency for a production service?  
*Good answer includes:* p95 = 95th percentile = worst latency for 95% of requests, mean can be skewed by fast responses hiding occasional slow ones, users experience tail latency (p95/p99) not mean

**Q2 (Code Structure):** What does the fallback to GreedyAgent accomplish?  
*Good answer includes:* service stays available (not returning 500), users get a degraded but functional response, error is logged for alerting, no silent failures

**Q3 (Specific Logic):** What does Pydantic validation catch that a manual `if len(obs) != 11` check doesn't?  
*Good answer includes:* type coercion (string "1.0" → float), nested validation, automatic error messages with field names, OpenAPI schema generation, declarative vs imperative

**Q4 (What If):** A bad actor sends 10,000 requests per second to `/act`. What happens with and without rate limiting?  
*Good answer includes:* without: server resource exhaustion, other users affected, potential crash; with: requests beyond limit get 429 Too Many Requests, legitimate traffic continues, service stays up

---

## Master Quiz — Final Project Sign-off

*Before calling the project complete, answer all of these:*

1. Explain the complete training loop in your own words, from `train.py` startup to saving the best model checkpoint.

2. What is the key difference between DQN and PPO? In what scenario would you choose one over the other for a new RL problem?

3. The agent performs well in training (95% success rate) but drops to 60% in production. Name 3 things you'd investigate.

4. How would you add a completely new environment (say, a different gridworld with obstacles) without modifying `agents/dqn.py` or `training/train.py`?

5. A request comes in: `POST /act {"observation": [0.5, 0.5, 0, 0, 0, 0, 0, 0, 0, 0]}`. What happens at each step of the serving layer?

6. Your manager asks: "How do we know this RL agent is actually better than just moving toward the goal?" What do you show them?

7. Explain what the Bellman equation says in one sentence without using the words "discount" or "Q-value."

---

## Your Quiz History

| Date | Phase | Questions Asked | Passed? | Notes |
|------|-------|-----------------|---------|-------|
| | | | | |

*Update this table after every quiz session.*

---

*Remember: The quiz is not a test of whether you read the docs. It's a test of whether you understand the code well enough to reason about it, extend it, and debug it.*
