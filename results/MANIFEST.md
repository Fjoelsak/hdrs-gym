# Results manifest

Every number and figure in the paper maps to files in this folder. Folder names inside
`results/` are the names used during the experiments (they are inconsistent, e.g.
`eval_s34`, `run38a`, `ablation_43`); this manifest is the translation layer. Paths are
relative to `results/`.

Conventions
- Each evaluation CSV holds one row per episode (30 episodes). The `seed` column records
  the episode seeds: `0..29` unless stated otherwise below.
- PPO results are per training seed (`..._seed<N>`); heuristics and Iterated Greedy are
  deterministic given the episode seed and are stored once per configuration.
- Standard deviations in the paper are population standard deviations over episodes
  (`numpy.std`); the standard deviation across PPO training seeds (e.g. `211.9 ± 3.1`) is the sample standard deviation of the seed means.
- PPO policies were trained for 15M steps with `--scheduling-stages 3 4` (smartphone; the
  command-line record of the older Bernoulli runs `run35*` was not preserved) or the
  stages fixed in the automotive config. Trained checkpoints are not part of this deposit.

## Paper item -> data -> script

| Paper item | Label | Data (under `results/`) | Script |
|---|---|---|---|
| Medium-load evaluation | `tab:results-medium` | `eval_s34_heuristics/medium/*.csv` (Random, FIFO, SPT, SRPT, SetupAwareSRPT, Iterated Greedy); `eval_s34/medium_seed{0..4}/medium/` (PPO, 5 seeds, incl. `wilcoxon.csv`) | `wilcoxon_n_finished.py` |
| Reward vs. finished jobs | `fig:reward-throughput` | same files as above | `plot_reward_throughput.py` |
| Setup-intensity sweep, 5 setup levels x 2 loads | `fig:robustness-grid` | `robustness_grid.csv`, derived from `eval_s34/medium_sweep_*_seed*` (PPO, 3 seeds) and `eval_s34_heuristics/medium_sweep_*` | `plot_robustness_grid.py` |
| Automotive case study | `tab:results-automotive` | `automotive_medium/` (heuristics, IG); `automotive_medium_seed{0..4}/` (PPO, 5 seeds) | `wilcoxon_n_finished.py` |
| Automotive adjacency control | text, failure section | `automotive_medium_adjacent_seed{0..2}/` (PPO, IG and heuristics are in each seed folder) | - |
| Disturbance regimes | `fig:regimes`, `tab:regimes` | `cv_sweep_heuristics.csv`, `ig_sweep.csv`, `failure_stress_heuristics.csv`, `rework_sweep.csv` | `plot_regimes.py` |
| Failure analysis | `tab:failure-analysis` | PPO: `eval/sweep_eta{1500,750,350}_seed{0..2}/` (evaluation seeds 100..129), `eval/run38a_seed{0..4}/` (eta 500), `eval/run35_seed{0,1}/`, `eval/run35b_seed2/` (Bernoulli); SetupAwareSRPT and IG: `ig_sweep.csv`, `failure_stress_heuristics.csv`, `eval_s34_heuristics/medium/` | - |
| Weibull throughput bars, with/without `machine_age` | `fig:run38-eval` | `eval/run38a_seed{0..4}/` (with), `eval/run38b_seed{0..4}/` (without), `failure_stress_heuristics.csv` | `plot_run38_eval.py` |
| Learning curves, with/without `machine_age` | text, failure section | `training_logs/` (see "Known gaps") | `plot_run38_ablation.py` |
| Mechanism: changeovers avoided | `tab:mechanism`, `fig:mechanism` | `episode_strategy/run38a_seed{0..4}/episode_strategy.csv` | `plot_mechanism.py` |
| Feature ablation | `sec:ablation` | `ablation_40b` (no `machine_last_product`), `ablation_41b` (no `same_type`), `ablation_42` (no SRPT rank), `ablation_43` (minimal observation), each `seed{0..2}/medium/`, evaluation seeds 100..129; baselines in `ablation_baselines/medium/` | - |
| Lambda and PBRS cells | Sec. 6 text | `eval_s34/medium_lambda{012,015}_seed{0..2}/`, `eval_s34/medium_pbrs_seed{0..2}/`, heuristics and IG in `eval_s34_heuristics/` | - |
| Reward diagnosis | `tab:reward-diagnosis` | `reward_diagnosis/reward_diagnosis.csv` | `../demo/reward_diagnosis.py` |
| Iterated Greedy tuning | text, baselines section | `ig_tuning_run2.csv`, `ig_comparison.csv` | `tune_iterated_greedy.py` |
| Plants, processing times, parameters | `tab:stages`, `tab:proc-times`, `tab:env-params`, `tab:stages-auto`, `tab:proc-times-auto` | `../HDRSEnv/data/plant_*.json`, `../configs/*.json` | - |
| PPO hyperparameters | `tab:ppo-params` | defaults in `../demo/train_ppo.py` | - |
| Process overview, Gantt chart | `fig:process`, `fig:gantt-ramp` | static figure files, no generating script | - |

## Configuration names

The research repository used shorter names. Same plant, load and reward; `scheduling_stages`
is fixed to `[3, 4]` in the smartphone configs (the experiments passed it on the command line).

| Name in result folders | Config in `configs/` |
|---|---|
| `medium` | `smartphone_medium_load` |
| `low`, `high` | `smartphone_low_load`, `smartphone_high_load` |
| `dynamic_medium` | `smartphone_failures_poisson` (iid Bernoulli failures) |
| `dynamic_medium_weibull` | `smartphone_failures_weibull` |
| `dynamic_medium_weibull_high` (eta = 500) | `smartphone_failures_weibull_severe` |
| `dynamic_medium_weibull_eta{1500,750,350}` | `smartphone_failures_weibull_eta{1500,750,350}` |
| `medium_sweep_<setup>_<load>` | `smartphone_sweep_<setup>_<load>` |
| `medium_lambda012`, `medium_lambda015` | `smartphone_lambda012`, `smartphone_lambda015` |
| `medium_pbrs` | `smartphone_pbrs` |
| `medium_seqreward` | `smartphone_seqreward` |
| `automotive_medium` | `automotive_medium_load` |
| `automotive_medium_adjacent` | `automotive_medium_load_adjacent` |

Setup levels: `lowsetup` 12.5 min, `medsetup` 25 min (the case study), `highsetup` 50 min,
`vhighsetup` 37.5 min, `xhighsetup` 62.5 min cross-type changeover at S3/S4.

## Seeds

| Experiment | PPO training seeds | Episodes | Episode seeds |
|---|---|---|---|
| medium (Table 5) | 0-4 | 30 | 0..29 |
| setup sweep, lambda, PBRS | 0-2 | 30 | 0..29 |
| automotive, 5 seeds pooled | 0-4 | 30 | 0..29 |
| automotive adjacency | 0-2 | 30 | 0..29 |
| Weibull eta = 500 (`run38a`/`run38b`) | 0-4 | 30 | 0..29 |
| Weibull eta sweep | 0-2 | 30 | 100..129 |
| feature ablation | 0-2 | 30 | 100..129 |
| Bernoulli (`run35`) | 0-2 | 30 | 0..29 |

## Regenerating

Heuristics and Iterated Greedy need no training (`requirements-dev.txt` is enough):

```bash
python demo/evaluation.py --agents random fifo spt srpt srpt_setup iterated_greedy \
    --configs smartphone_medium_load --runs 30 --scheduling-stages 3 4 --out-dir results/regen
python demo/reward_diagnosis.py --runs 30 --out-dir results/reward_diagnosis
```

Figures: `python results/plot_<name>.py` writes into `results/figures/`.
PPO evaluation needs Ray and a trained checkpoint (`demo/train_ppo.py`, see the README for the
training command).

## Known gaps

- Training logs of the `38b` seeds 2-4 (without `machine_age`) are not in this deposit;
  `plot_run38_ablation.py` skips missing logs, so that figure shows only seeds 0-1 for the
  "without" condition until they are added.
- Trained PPO checkpoints are not included (size); evaluation CSVs are.
- `tab:reward-diagnosis` was recomputed with `demo/reward_diagnosis.py`; the original
  one-off replay was not preserved.
- The `tab:reward-diagnosis` replay (30 episodes, seeds 0-29) reproduces SetupAwareSRPT exactly (213.6 jobs, 2673 reward, as in `eval_s34_heuristics`). Iterated Greedy gives 232.5 jobs / 2462 reward in the replay versus 236.8 / 2469 in `eval_s34_heuristics`, because IG is deterministic only given its RNG stream and the replay draws a different stream (different streams move the mean by a few jobs); the qualitative result (lower reward, more jobs) is the same.
