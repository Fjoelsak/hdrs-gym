# Changelog

All notable changes to HDRS-Gym are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-27

First public release.

### Added

- Gymnasium environment for a circular remanufacturing flow shop: stochastic
  arrivals, quality-dependent routing (scrap / normal / high-quality bypass),
  sequence-dependent setup times, machine failures (Poisson or Weibull) and
  action masking; registered as `HDRS-v0`.
- Seeded episodes with common random numbers: for a given seed all schedulers
  face the same jobs and machine failures.
- Rank-based dense reward (default), sequence-rank variant, sparse
  job-completion reward and optional potential-based shaping on top of it
  (off by default), selectable per configuration.
- Baseline agents in `HDRSEnv.agents`: Random (seedable), Greedy FIFO, SPT,
  SRPT, SetupAwareSRPT and a rolling-horizon Iterated Greedy metaheuristic.
- Recurrent (LSTM) PPO agent with action masking on RLlib, plus training,
  evaluation and decision-analysis scripts in `demo/`.
- Smartphone and automotive plant configurations with load, failure
  and reward variants in `configs/`; `load_config` also accepts the path
  of a user-defined scenario file, as do the training and evaluation scripts.
- `examples/powertools/`: a user-defined plant and scenario with an
  evaluation and Gantt-chart script.
- `docs/environment.md`: formal specification of observation, actions,
  reward and termination.
- `render()` returns a matplotlib Gantt chart of the episode.
- Packaging via `pyproject.toml` (`src/` layout) with optional extras `rl` and `dev`,
  `CITATION.cff`, test suite and GitHub Actions CI.

[1.0.0]: https://github.com/Fjoelsak/hdrs-gym/releases/tag/v1.0.0
