<h1 align="center">HDRS-Gym</h1>

<p align="center">
  A Gymnasium-compatible reinforcement learning environment for scheduling in
  circular remanufacturing flow shops.
</p>

<p align="center">
  <a href="https://github.com/Fjoelsak/hdrs-gym/actions/workflows/python-tests.yml">
    <img src="https://github.com/Fjoelsak/hdrs-gym/actions/workflows/python-tests.yml/badge.svg" alt="Run Python tests">
  </a>
</p>

## About

HDRS-Gym (hybrid disassembly-remanufacturing system) simulates a plant in which returned end-of-life
products are disassembled, their components assessed for reuse, and routed
through a sequence of processing stages with sequence-dependent setup times
before final inspection. Stochastic arrivals, uncertain component condition,
machine failures (including Weibull wear-out), rework, and quality-dependent
inspection can all be enabled or disabled independently, so the environment
covers a range of disturbance regimes rather than a single fixed scenario.

Alongside the environment, this repository provides:

- A maskable, recurrent (LSTM) PPO agent built on [RLlib](https://docs.ray.io/en/latest/rllib/index.html)
- A random baseline and four dispatching rules (FIFO, SPT, SRPT, SetupAwareSRPT)
- A rolling-horizon **Iterated Greedy** metaheuristic baseline, an established
  method for flow shops with sequence-dependent setups, in the same interface
  as the learned and rule-based agents
- Two pre-configured case studies (smartphone and automotive remanufacturing)
  at several load and failure conditions

See [Citation](#citation) below.

## Installation

```bash
git clone https://github.com/Fjoelsak/hdrs-gym.git
cd hdrs-gym
pip install -e ".[rl,dev]"   # environment, all agents incl. PPO, tests
pip install -e ".[dev]"      # environment and non-learned baselines only, no Ray/Torch
```

Python 3.10 to 3.12 is supported (numpy 1.26 and ray 2.40 have no packages for
newer versions). Install in editable mode from the clone: the scenario files in
`configs/` are read from the repository root.

## Quickstart

```python
from HDRSEnv.config import load_config
from HDRSEnv.manufacturing_env import TTAEnvironment
from HDRSEnv.agents.SetupAwareSRPTAgent import SetupAwareSRPTAgent

config = load_config("smartphone_medium_load")
env = TTAEnvironment(config)
agent = SetupAwareSRPTAgent(env)

obs, _ = env.reset(seed=0)
done = False
while not done:
    action = agent.select_action(obs)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

n_finished = len(env.job_manager.get_finished_jobs())
print(f"Finished {n_finished} jobs")
```

`reset(seed=...)` reproduces an episode, and schedulers run with the same seed
face the same jobs and machine failures.

The environment is also registered with Gymnasium:

```python
import gymnasium as gym
import HDRSEnv  # registers HDRS-v0
from HDRSEnv.config import load_config

env = gym.make("HDRS-v0", config=load_config("smartphone_medium_load"))
```

## Environment

`TTAEnvironment` (`src/HDRSEnv/manufacturing_env.py`) models a plant with a
disassembly/quality-assessment stage, a configurable number of sequential
processing stages, and a final inspection stage. Disassembly and inspection
are handled automatically; the agent controls job assignment at the
processing stages listed in `scheduling_stages` of the scenario file (default:
all stages). The included scenarios let the agent control the bottleneck
stages; the other stages are dispatched by FIFO instead of adding
uninformative decisions to the action space.

**Action space**: `Discrete(|controlled stages| × action_window + 1)`. The
agent picks a `(stage, job)` pair from a sliding window of the oldest queued
jobs at each controlled stage; the environment assigns the job to whichever
available machine at that stage minimises setup-adjusted remaining time. The
final action is always NOOP. Hard action masking is supported via
`get_action_mask()`.

**Observation space**: a `Dict` with the action mask, per-job queue features
(product type, recycled-component fraction, wait time, processing time at the
stage, processing time downstream, the rank within the window by remaining time
including the current stage, a same-type indicator), per-machine state (remaining time, last
product type, failure state, age), and global features (elapsed time, jobs in
system, finished jobs, failed machines). The rank feature ignores setups.

The full specification (decision epochs, all features with formulas, action
masking and machine choice, every reward term, termination, and how
`PPOAgent` consumes the observation) is in
[docs/environment.md](docs/environment.md).

**Reward**: a weighted sum of terms, each switched on by a non-zero weight in
the scenario file; see [Reward configuration](#reward-configuration). The
included scenarios use a dense, rank-based reward paid at each assignment.

**Episode termination**: `time >= MAX_TIME` or `finished_jobs == max_jobs`.

## Reward configuration

The reward of a step is the sum of the terms below. A term is off when its
weight is 0, so reward designs are compared by editing the scenario file only.

```
r =  alpha        * (jobs finished in this step)
   + stage_reward * (1 - rank)                  # rank reward, or a flat stage reward
   + wait_coef    * (1 - wait_rank)             # aging reward
   + shaping_coef * (gamma_pbrs * Phi(s') - Phi(s))
   - setup_coef   * (setup - same_type_setup) / MAX_TIME
```

| Key | Default | Meaning |
|---|---|---|
| `alpha` | required | Reward per finished job (sparse). |
| `stage_reward` | `0.0` | Weight of the stage reward at agent-controlled stages. |
| `stage_reward_rank_weighted` | `false` | `false`: flat `stage_reward` per completed stage. `true`: rank reward `stage_reward * (1 - rank)`, where `rank` in [0, 1] is the normalised rank of the chosen job among the jobs in the action window of its stage (0 = highest priority). |
| `stage_reward_setup_adjusted` | `false` | Ranking criterion of the rank reward. `false`: estimated remaining processing time from the current stage to the end of the plant. `true`: effective remaining time, i.e. setup time on the best available machine + processing time at this stage + remaining processing time downstream. |
| `stage_reward_sequence_horizon` | `1` | With setup adjustment only: for `H > 1`, a candidate is ranked by the summed effective remaining time of a greedy `H`-step continuation that starts with it. `1` gives the single-step rank. |
| `stage_reward_deferred` | `false` | Rank reward only: `false` pays it at assignment, `true` when the job completes the stage. |
| `wait_coef` | `0.0` | Aging reward `wait_coef * (1 - wait_rank)`; the longest-waiting job in the window has `wait_rank = 0`. |
| `setup_coef` | `0.0` | Penalty for the extra setup time of a cross-type changeover, normalised by `MAX_TIME`. |
| `shaping_coef` | `0.0` | Potential-based shaping (Ng et al., 1999) with `Phi(s) = -(remaining work of the jobs on stage machines) / MAX_TIME`, evaluated at consecutive observed states. Meant as an add-on to `alpha`: it leaves the optimal policy approximately unchanged (see [docs/environment.md](docs/environment.md)) and defines no objective of its own. |
| `gamma_pbrs` | `0.999` | Discount of the shaping term; must equal the agent's discount factor (`0.99` in `demo/train_ppo.py`). |

Examples from `configs/`:

- `smartphone_medium_load`: dense rank reward at assignment
  (`stage_reward = 5`, rank-weighted, setup-adjusted), all other terms off.
- `smartphone_seqreward`: as above with `stage_reward_sequence_horizon = 3`.

## Agents

| Agent | File | Description |
|---|---|---|
| `RandomAgent` | `src/HDRSEnv/agents/RandomAgent.py` | Uniformly random valid action |
| `GreedyFIFOAgent` | `src/HDRSEnv/agents/GreedyFIFOAgent.py` | Oldest job first |
| `SPTAgent` | `src/HDRSEnv/agents/SPTAgent.py` | Shortest processing time at the current stage |
| `SRPTAgent` | `src/HDRSEnv/agents/SRPTAgent.py` | Shortest total remaining processing time |
| `SetupAwareSRPTAgent` | `src/HDRSEnv/agents/SetupAwareSRPTAgent.py` | SRPT plus setup cost, the strongest dispatching rule |
| `IteratedGreedyAgent` | `src/HDRSEnv/agents/IteratedGreedyAgent.py` | Rolling-horizon iterated greedy; reduces to SetupAwareSRPT at horizon 1 |
| `PPOAgent` | `src/HDRSEnv/agents/PPOAgent.py` | Maskable recurrent PPO via RLlib |

## Configurations

Pre-defined scenarios live as JSON files in `configs/`. All smartphone
scenarios differ from `smartphone_medium_load` only in the factor named below:

| Config | Case study | Notes |
|---|---|---|
| `smartphone_low_load` | Smartphone | 0.04 arrivals/min, below capacity |
| `smartphone_medium_load` | Smartphone | Main scenario: 0.06 arrivals/min, slightly above capacity, no failures |
| `smartphone_high_load` | Smartphone | 0.08 arrivals/min, well above capacity |
| `smartphone_failures_poisson` | Smartphone | Memoryless machine failures |
| `smartphone_failures_weibull` | Smartphone | Weibull wear-out failures |
| `smartphone_failures_weibull_severe` | Smartphone | Weibull wear-out, higher failure rate |
| `automotive_medium_load` | Automotive | Five stages, two non-adjacent bottlenecks, different product mix |
| `smartphone_seqreward` | Smartphone | Sequence-based rank reward (horizon 3) |

Load one with `HDRSEnv.config.load_config(name)`. New scenarios can be added
by dropping another JSON file into `configs/` following the same schema, or
kept anywhere and loaded by path: `load_config("path/to/scenario.json")`
resolves the scenario's `plant_config_file` relative to the scenario file.

## Example: a user-defined plant

`examples/powertools/` defines a plant and scenario that are not part of the
bundled configurations (remanufacturing of electric power tools, two days of
operation with Weibull failures, processing-time noise and rework) and
evaluates all non-learned agents on it:

```bash
python examples/powertools/run_example.py --runs 30 --out example.csv
python examples/powertools/run_example.py --set arrival_rate=0.09   # override a scenario value
python examples/powertools/run_example.py --gantt gantt.png         # Gantt chart of one IG episode
```

`env.render()` draws a Gantt chart of the episode so far and returns the
matplotlib figure without showing it; call `plt.show()` or
`fig.savefig(path)`.

## Training PPO

Requires the `rl` extra (`pip install -e ".[rl,dev]"`).

```bash
# default: medium-load smartphone config, single seed 0, 2M timesteps
python demo/train_ppo.py

# high-load config, 3 seeds, more timesteps
python demo/train_ppo.py --config smartphone_high_load --seeds 0 1 2 --timesteps 15000000

# a scenario file of your own instead of a bundled name
python demo/train_ppo.py --config examples/powertools/scenario_powertools.json

# see all options
python demo/train_ppo.py --help
```

Checkpoints are saved under
`demo/logs/<config>_<model>_<obs_tag>_<sched_tag>_seed<N>/`.

## Evaluation

```bash
# Heuristics and the metaheuristic, no PPO model needed
python demo/evaluation.py --agents random fifo spt srpt srpt_setup iterated_greedy \
    --configs smartphone_medium_load --runs 30

# Include a trained PPO model
python demo/evaluation.py --agents ppo --configs smartphone_medium_load --runs 30 \
    --ppo-models smartphone_medium_load:demo/logs/smartphone_medium_load_lstm_full_sAll_seed0/final

# A scenario file: --ppo-models and the output use its name without ".json"
python demo/evaluation.py --agents srpt_setup iterated_greedy ppo --runs 30 \
    --configs examples/powertools/scenario_powertools.json \
    --ppo-models scenario_powertools:demo/logs/scenario_powertools_lstm_full_sAll_seed0/final
```

Writes per-episode CSVs, a `summary.csv` (mean ± std per agent), and, when a
PPO model is included, a `wilcoxon.csv` with paired Wilcoxon signed-rank
tests on reward, throughput and mean lead time against every heuristic
(uncorrected for multiple comparisons). Output goes to `--out-dir` (default
`demo/results/`).

`demo/analyze_episode_strategy.py` and `demo/analyze_ppo_decisions.py`
provide deeper, episode- and decision-level comparisons between a trained
PPO model and SetupAwareSRPT.

## Tests

```bash
pytest tests/
```

Unit and integration tests covering the environment, job lifecycle, machine
failure/repair logic, the Gymnasium registration, and every agent. The
Iterated Greedy tests check that it is deterministic for a fixed RNG and that
it reduces to SetupAwareSRPT at horizon 1.

## Citation

If you use this environment, please cite the software (metadata in
[`CITATION.cff`](CITATION.cff); GitHub's "Cite this repository" button
exports it):

```bibtex
@software{stein2026hdrsgym,
  title   = {{HDRS-Gym}: a Gymnasium environment for scheduling in
             circular remanufacturing flow shops},
  author  = {Stein, Nicolas and Mishra, Ashutosh and Kittel, Fabian},
  version = {1.0.0},
  year    = {2026},
  doi     = {10.5281/zenodo.25700828},
  url     = {https://github.com/Fjoelsak/hdrs-gym}
}
```

## License

MIT, see [LICENSE.txt](LICENSE.txt).
