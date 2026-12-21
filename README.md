<h1 align="center">HDRS-Gym</h1>

<p align="center">
  A Gymnasium-compatible reinforcement learning benchmark for scheduling in
  circular remanufacturing flow shops.
</p>

<p align="center">
  <a href="https://github.com/Fjoelsak/hdrs-gym/actions/workflows/python-tests.yml">
    <img src="https://github.com/Fjoelsak/hdrs-gym/actions/workflows/python-tests.yml/badge.svg" alt="Run Python tests">
  </a>
</p>

## About

HDRS-Gym simulates a remanufacturing plant in which returned end-of-life
products are disassembled, their components assessed for reuse, and routed
through a sequence of processing stages with sequence-dependent setup times
before final inspection. Stochastic arrivals, uncertain component condition,
machine failures (including Weibull wear-out), rework, and quality-dependent
inspection can all be enabled or disabled independently, so the benchmark
covers a range of disturbance regimes rather than a single fixed scenario.

Alongside the environment, this repository provides:

- A maskable, recurrent (LSTM) PPO agent built on [RLlib](https://docs.ray.io/en/latest/rllib/index.html)
- Five dispatching-rule baselines (Random, FIFO, SPT, SRPT, SetupAwareSRPT)
- A rolling-horizon **Iterated Greedy** metaheuristic baseline, an established
  method for flow shops with sequence-dependent setups, in the same interface
  as the learned and rule-based agents
- Two pre-configured case studies (smartphone and automotive remanufacturing)
  at several load and failure conditions

This code accompanies a manuscript currently under review; `results/` holds
the data behind its tables and figures. See [Citation](#citation) below.

## Installation

```bash
git clone https://github.com/Fjoelsak/hdrs-gym.git
cd hdrs-gym
pip install -e ".[rl,dev]"   # environment, all agents incl. PPO, tests
pip install -e ".[dev]"      # environment and non-learned baselines only, no Ray/Torch
```

Install in editable mode from the clone: the scenario files in `configs/` and
the result deposit in `results/` are read from the repository root. The pinned
`requirements.txt` (with Ray/Torch) and `requirements-dev.txt` (without) remain
available for reproducing the paper environment exactly.

## Quickstart

```python
from HDRSEnv.config import load_config
from HDRSEnv.manufactoring_env import TTAEnvironment
from agents.SetupAwareSRPTAgent import SetupAwareSRPTAgent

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

The environment is also registered with Gymnasium:

```python
import gymnasium as gym
import HDRSEnv  # registers HDRS-v0
from HDRSEnv.config import load_config

env = gym.make("HDRS-v0", config=load_config("smartphone_medium_load"))
```

## Environment

`TTAEnvironment` (`HDRSEnv/manufactoring_env.py`) models a plant with a
disassembly/quality-assessment stage, a configurable number of sequential
processing stages, and a final inspection stage. Disassembly and inspection
are handled automatically; the agent controls job assignment at one or more
processing stages, chosen by a utilisation analysis — non-bottleneck stages
are dispatched by FIFO instead of adding uninformative decisions to the
action space.

**Action space**: `Discrete(|controlled stages| × action_window + 1)`. The
agent picks a `(stage, job)` pair from a sliding window of the oldest queued
jobs at each controlled stage; the environment assigns the job to whichever
available machine at that stage minimises setup-adjusted remaining time. The
final action is always NOOP. Hard action masking is supported via
`get_action_mask()`.

**Observation space**: a `Dict` with per-job queue features (product type,
recycled-component fraction, wait time, processing-time and remaining-time
ranks, a same-type/changeover indicator), per-machine state (remaining time,
last product type, failure/age), and global features (elapsed time, jobs in
system). See `HDRSEnv/manufactoring_env.py` for the full feature list.

**Reward**: a rank-based dense reward by default — each assignment is scored
by its rank among the currently available alternatives under a setup-aware
cost function. This reward is maximised by the greedy SetupAwareSRPT rule;
see the accompanying paper for the derivation and its consequences. Potential-based shaping is available as an alternative
(`shaping_coef`, `stage_reward=0.0`).

**Episode termination**: `time >= MAX_TIME` or `finished_jobs == max_jobs`.

## Agents

| Agent | File | Description |
|---|---|---|
| `RandomAgent` | `agents/RandomAgent.py` | Uniformly random valid action |
| `GreedyFIFOAgent` | `agents/GreedyFIFOAgent.py` | Oldest job first |
| `SPTAgent` | `agents/SPTAgent.py` | Shortest processing time at the current stage |
| `SRPTAgent` | `agents/SRPTAgent.py` | Shortest total remaining processing time |
| `SetupAwareSRPTAgent` | `agents/SetupAwareSRPTAgent.py` | SRPT plus setup cost, the strongest dispatching rule |
| `IteratedGreedyAgent` | `agents/IteratedGreedyAgent.py` | Rolling-horizon iterated greedy; reduces to SetupAwareSRPT at horizon 1 |
| `PPOAgent` | `agents/PPOAgent.py` | Maskable recurrent PPO via RLlib |

## Configurations

Pre-defined scenarios live as JSON files in `configs/`:

| Config | Case study | Notes |
|---|---|---|
| `smartphone_low_load` | Smartphone | Below-capacity load |
| `smartphone_medium_load` | Smartphone | Main scenario, no failures |
| `smartphone_high_load` | Smartphone | Above-capacity load |
| `smartphone_failures_poisson` | Smartphone | Memoryless machine failures |
| `smartphone_failures_weibull` | Smartphone | Weibull wear-out failures |
| `smartphone_failures_weibull_severe` | Smartphone | Weibull wear-out, higher failure rate |
| `automotive_medium_load` | Automotive | Five stages, two non-adjacent bottlenecks, different product mix |
| `automotive_medium_load_adjacent` | Automotive | Agent controls the adjacent stages S3 and S4 (adjacency control) |
| `smartphone_failures_weibull_eta{1500,750,350}` | Smartphone | Weibull failure-rate sweep |
| `smartphone_sweep_<setup>_<load>` | Smartphone | Changeover-cost sweep (12.5 to 62.5 min) at medium and high load |
| `smartphone_lambda012`, `smartphone_lambda015` | Smartphone | Reward-scale (lambda) variants |
| `smartphone_pbrs` | Smartphone | Potential-based reward shaping variant |
| `smartphone_seqreward` | Smartphone | Sequence-based rank reward (horizon 3) |

Load one with `HDRSEnv.config.load_config(name)`. New scenarios can be added
by dropping another JSON file into `configs/` following the same schema.

## Training PPO

```bash
# default: medium-load smartphone config, single seed 0, 2M timesteps
python demo/train_ppo.py

# high-load config, 3 seeds, more timesteps
python demo/train_ppo.py --config smartphone_high_load --seeds 0 1 2 --timesteps 15000000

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
    --ppo-models smartphone_medium_load:demo/logs/smartphone_medium_load_seed0/best
```

Writes per-episode CSVs, a `summary.csv` (mean ± std per agent), and, when a
PPO model is included, a `wilcoxon.csv` with paired Wilcoxon signed-rank
tests against every heuristic. Output goes to `--out-dir` (default
`demo/results/`).

`demo/analyze_episode_strategy.py` and `demo/analyze_ppo_decisions.py`
provide deeper, episode- and decision-level comparisons between a trained
PPO model and SetupAwareSRPT.

## Results of the accompanying paper

`results/` holds the evaluation data behind every table and figure of the paper
(per-episode CSVs, 30 episodes each) and the scripts that turn them into figures.
`results/MANIFEST.md` maps each paper item to its files, configs, seeds and commands.

```bash
# regenerate a figure from the stored CSVs
python results/plot_reward_throughput.py      # writes results/figures/

# re-run the training-free baselines (heuristics, Iterated Greedy)
python demo/evaluation.py --agents random fifo spt srpt srpt_setup iterated_greedy     --configs smartphone_medium_load --runs 30 --scheduling-stages 3 4 --out-dir results/regen

# reward diagnosis (SetupAwareSRPT vs Iterated Greedy under two rank-reward formulations)
python demo/reward_diagnosis.py --runs 30 --out-dir results/reward_diagnosis
```

Trained PPO checkpoints are not included; the PPO rows are stored as evaluation CSVs.

## Tests

```bash
pytest tests/
```

Unit and integration tests covering the environment, job lifecycle, machine
failure/repair logic, the Gymnasium registration, and every agent. The
Iterated Greedy tests check that it is deterministic for a fixed RNG and that
it reduces to SetupAwareSRPT at horizon 1.

## Citation

If you use this benchmark, please cite the software (metadata in
[`CITATION.cff`](CITATION.cff); GitHub's "Cite this repository" button
exports it):

```bibtex
@software{stein2026hdrsgym,
  title   = {{HDRS-Gym}: a Gymnasium benchmark for scheduling in
             circular remanufacturing flow shops},
  author  = {Stein, Nicolas and Mishra, Ashutosh and Kittel, Fabian},
  version = {1.0.0},
  year    = {2026},
  url     = {https://github.com/Fjoelsak/hdrs-gym}
}
```

## License

MIT, see [LICENSE](LICENSE).
