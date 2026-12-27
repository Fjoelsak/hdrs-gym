#!/usr/bin/env python
"""
Reproducible multi-run evaluation script for TTAEnvironment.

Evaluates Random, GreedyFIFO, SPT, SRPT, SetupAwareSRPT, and PPO agents across load configurations.
Outputs per-run metrics to CSV and prints a mean ± std summary table.
When PPO results are present, pairwise Wilcoxon signed-rank tests on episode
reward, throughput and mean lead time are run against each heuristic baseline
(α = 0.05, not corrected for multiple comparisons).

Usage
-----
# All heuristics, all three smartphone load configs, 30 runs each:
python demo/evaluation.py --agents random fifo spt srpt srpt_setup \\
    --configs smartphone_low_load smartphone_medium_load smartphone_high_load --runs 30

# Evaluate a trained PPO model on the medium-load config:
python demo/evaluation.py --agents ppo --configs smartphone_medium_load --runs 30 \\
    --ppo-models smartphone_medium_load:demo/logs/smartphone_medium_load_lstm_full_sAll_seed0/final

# Evaluate PPO alongside every heuristic on multiple configs, one model per config:
python demo/evaluation.py --agents random fifo spt ppo \\
    --configs smartphone_low_load smartphone_medium_load smartphone_high_load --runs 30 \\
    --ppo-models smartphone_low_load:demo/logs/smartphone_low_load_lstm_full_sAll_seed0/final \\
                 smartphone_medium_load:demo/logs/smartphone_medium_load_lstm_full_sAll_seed0/final \\
                 smartphone_high_load:demo/logs/smartphone_high_load_lstm_full_sAll_seed0/final

# A user-defined scenario file; <config> is then the file name without ".json":
python demo/evaluation.py --agents srpt_setup iterated_greedy ppo --runs 30 \\
    --configs examples/powertools/scenario_powertools.json \\
    --ppo-models scenario_powertools:demo/logs/scenario_powertools_lstm_full_sAll_seed0/final

Output
------
<out_dir>/<config>/
  <agent>_<config>.csv     - per-run metrics (one row per run)
  summary.csv              - mean ± std for every agent in this config
  wilcoxon.csv             - Wilcoxon p-values: PPO vs each baseline, per metric
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
from scipy import stats

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from HDRSEnv.manufacturing_env import TTAEnvironment
from HDRSEnv.config import load_config, scenario_arg
from HDRSEnv.agents.RandomAgent import RandomAgent
from HDRSEnv.agents.GreedyFIFOAgent import GreedyFIFOAgent
from HDRSEnv.agents.SPTAgent import SPTAgent
from HDRSEnv.agents.SRPTAgent import SRPTAgent
from HDRSEnv.agents.SetupAwareSRPTAgent import SetupAwareSRPTAgent
from HDRSEnv.agents.IteratedGreedyAgent import IteratedGreedyAgent
# PPOAgent is imported lazily (see _build_agent below): it pulls in ray/torch,
# which only the "rl" extra installs, so the heuristics and tests run without it.

HEURISTIC_AGENTS = ["random", "fifo", "spt", "srpt", "srpt_setup", "iterated_greedy"]
ALL_AGENTS = HEURISTIC_AGENTS + ["ppo"]

# Metrics shown in the printed summary table and written to summary.csv.
SUMMARY_METRICS = [
    "total_reward",
    "n_finished",
    "makespan",
    "mean_lead_time",
    "mean_utilisation",
    "mean_queue_len",
]


# Metrics compared by the paired Wilcoxon tests. The reward is only a training
# proxy, so throughput and lead time are tested as well.
WILCOXON_METRICS = ["total_reward", "n_finished", "mean_lead_time"]


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------

def _run_episode(env: TTAEnvironment, agent, obs: dict, info: dict) -> dict:
    """
    Run one episode starting from the given initial (obs, info) and return metrics.

    Parameters
    ----------
    env : TTAEnvironment
        Already-reset environment.
    agent :
        Any agent with a ``select_action(obs)`` method.
    obs : dict
        Initial observation from ``env.reset()``.
    info : dict
        Initial info dict from ``env.reset()`` (contains action_mask).

    Returns
    -------
    dict
        Keys: total_reward, n_finished, makespan, mean_lead_time,
        mean_utilisation, util_S1 … util_SQ, mean_queue_len.
    """
    total_reward = 0.0
    queue_sums: list[float] = []   # mean queue length across stages per step
    done = False

    while not done:
        # PPOAgent accepts an optional info kwarg; heuristics ignore it silently
        # by not declaring it. Use the common denominator: always pass obs only,
        # PPO will retrieve the mask internally via env.get_action_mask().
        action = agent.select_action(obs)
        if action is None:
            action = env.max_actions  # NOOP fallback

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated

        n_stages = env.machine_manager.number_of_stages
        queue_sums.append(
            float(np.mean([
                env.job_manager.get_queue_length(f"S{i + 1}")
                for i in range(n_stages)
            ]))
        )

    # --- Metrics from process_log ---
    process_log = env.job_manager.get_process_log()
    n_finished = len(env.job_manager.get_finished_jobs())

    # Makespan: latest finish time across all logged stages
    makespan = 0.0
    for (_, _, _, _, stages) in process_log:
        if stages:
            last = stages[-1]
            makespan = max(makespan, last[1] + last[2])  # start + duration

    mean_lead_time = env.job_manager.calc_avg_lead_time()

    # Machine utilisation per stage: busy_time / (n_machines * episode_time)
    n_stages = env.machine_manager.number_of_stages
    stage_busy = [0.0] * n_stages
    for (_, _, _, _, stages) in process_log:
        for (stage_name, _, duration, _) in stages:
            if stage_name.startswith("S") and stage_name[1:].isdigit():
                idx = int(stage_name[1:]) - 1
                stage_busy[idx] += duration

    episode_time = max(env.time, 1.0)
    utilisation = []
    for i in range(n_stages):
        n_machines = len(env.machine_manager.get_machines_by_stage(f"S{i + 1}"))
        utilisation.append(stage_busy[i] / (n_machines * episode_time))

    metrics: dict = {
        "total_reward": total_reward,
        "n_finished": n_finished,
        "makespan": makespan,
        "mean_lead_time": mean_lead_time,
        "mean_utilisation": float(np.mean(utilisation)),
        **{f"util_S{i + 1}": utilisation[i] for i in range(n_stages)},
        "mean_queue_len": float(np.mean(queue_sums)) if queue_sums else 0.0,
    }
    return metrics


# ---------------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------------

def _build_agent(agent_name: str, env: TTAEnvironment, ppo_model_path: str | None = None,
                 seed: int | None = None):
    """Construct the named agent; ``seed`` seeds the random agent's generator."""
    if agent_name == "random":
        return RandomAgent(env, seed=seed)
    if agent_name == "fifo":
        return GreedyFIFOAgent(env)
    if agent_name == "spt":
        return SPTAgent(env)
    if agent_name == "srpt":
        return SRPTAgent(env)
    if agent_name == "srpt_setup":
        return SetupAwareSRPTAgent(env)

    if agent_name == "iterated_greedy":
        return IteratedGreedyAgent(env)
    if agent_name == "ppo":
        if ppo_model_path is None:
            raise ValueError(
                "--ppo-models must include an entry for every config that PPO is evaluated on "
                "(e.g. --ppo-models medium:path/to/checkpoint/dir)"
            )
        from HDRSEnv.agents.PPOAgent import PPOAgent
        # RLlib PPOAgent is constructed from env_config + checkpoint path,
        # not from a live env instance. The env_config is read back from the env.
        # for_inference=True stops the restored checkpoint's remote rollout
        # workers immediately: this function only ever calls
        # select_action() in a manual step-by-step loop (_run_episode below),
        # never RLlib's own sampling, so those workers -- each a full Ray
        # actor process -- are unused overhead that competes for CPUs with
        # any other Ray cluster running concurrently (e.g. a training run).
        return PPOAgent(
            env.env_config, model_path=ppo_model_path,
            for_inference=True,
        )
    raise ValueError(f"Unknown agent: {agent_name!r}")


# ---------------------------------------------------------------------------
# Multi-run evaluation
# ---------------------------------------------------------------------------

def evaluate(
    agent_name: str,
    config_name: str,
    n_runs: int,
    ppo_model_path: str | None = None,
    base_seed: int = 0,
    obs_features: list[str] | None = None,
    args_scheduling_stages: list[int] | None = None,
    args_setup_coef: float | None = None,
    args_failure_prob: float | None = None,
) -> list[dict]:
    """
    Run ``n_runs`` independent evaluation episodes and return per-run metrics.

    Parameters
    ----------
    agent_name : str
        One of ``ALL_AGENTS``: 'random', 'fifo', 'spt', 'srpt', 'srpt_setup',
        'iterated_greedy', 'ppo'.
    config_name : str
        Name of a scenario in ``configs/``, e.g. 'smartphone_medium_load', or path
        to a scenario ``.json`` file.
    n_runs : int
        Number of independent episodes.
    ppo_model_path : str or None
        RLlib checkpoint directory of the PPO model for this config.
        Required when agent_name is 'ppo'.
    base_seed : int
        Seeds are assigned as base_seed, base_seed+1, …, base_seed+n_runs-1.
    obs_features : list of str or None
        Observation feature subset to pass to TTAEnvironment. Must match the
        features used during PPO training. When None, the environment default
        is used (sufficient for all heuristic agents).

    Returns
    -------
    list of dict
        One metric dict per run, augmented with 'run' and 'seed' keys.
    """
    cfg = load_config(config_name)
    if obs_features is not None:
        cfg["obs_features"] = obs_features
    if args_scheduling_stages is not None:
        cfg["scheduling_stages"] = args_scheduling_stages
    if args_setup_coef is not None:
        cfg["setup_coef"] = args_setup_coef
    if args_failure_prob is not None:
        cfg["failure_prob"] = args_failure_prob
    results = []

    for run_idx in range(n_runs):
        seed = base_seed + run_idx
        env = TTAEnvironment(cfg, seed=seed)
        obs, info = env.reset(seed=seed)
        agent = _build_agent(agent_name, env, ppo_model_path, seed=seed)
        metrics = _run_episode(env, agent, obs, info)
        metrics["run"] = run_idx
        metrics["seed"] = seed
        results.append(metrics)

    return results


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _save_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Saved: {path}")


def _print_summary(agent_name: str, config_name: str, results: list[dict]) -> None:
    print(f"\n  {'Agent':<10} {agent_name}  |  Config: {config_name}  |  Runs: {len(results)}")
    print(f"  {'Metric':<24} {'Mean':>10}  {'Std':>10}")
    print(f"  {'-' * 48}")
    for m in SUMMARY_METRICS:
        vals = [r[m] for r in results]
        print(f"  {m:<24} {np.mean(vals):>10.3f}  {np.std(vals):>10.3f}")


def _save_summary_csv(all_results: dict, path: Path) -> None:
    rows = []
    for (agent_name, config_name), results in all_results.items():
        row: dict = {"agent": agent_name, "config": config_name, "n_runs": len(results)}
        for m in SUMMARY_METRICS:
            vals = [r[m] for r in results]
            row[f"{m}_mean"] = float(np.mean(vals))
            row[f"{m}_std"] = float(np.std(vals))
        rows.append(row)
    _save_csv(rows, path)


def _wilcoxon_tests(
    ppo_results: list[dict],
    baseline_results: dict[str, list[dict]],
    config_name: str,
) -> list[dict]:
    """
    Run pairwise Wilcoxon signed-rank tests of PPO against each heuristic
    baseline on every metric in ``WILCOXON_METRICS``.

    Uses the first min(|ppo|, |baseline|) paired observations. Returns one row
    per (baseline, metric) pair.
    """
    rows = []
    print(f"\n  Wilcoxon signed-rank tests (PPO vs baselines) - config: {config_name}")
    print(f"  {'Baseline':<16} {'Metric':<16} {'Statistic':>10}  {'p-value':>10}  {'sig?':>4}")
    print(f"  {'-' * 62}")
    for baseline_name, base_results in baseline_results.items():
        n = min(len(ppo_results), len(base_results))
        for metric in WILCOXON_METRICS:
            try:
                stat, p = stats.wilcoxon(
                    [r[metric] for r in ppo_results[:n]],
                    [r[metric] for r in base_results[:n]],
                )
            except ValueError as exc:
                # Happens when all differences are zero (identical agents)
                stat, p = float("nan"), float("nan")
                print(f"  Warning: Wilcoxon failed for {baseline_name}, {metric}: {exc}")
            sig = "*" if p < 0.05 else ""
            print(f"  {baseline_name:<16} {metric:<16} {stat:>10.1f}  {p:>10.4f}  {sig:>4}")
            rows.append({
                "config": config_name,
                "baseline": baseline_name,
                "metric": metric,
                "n_pairs": n,
                "statistic": stat,
                "p_value": p,
                "significant_alpha05": p < 0.05,
            })
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate scheduling agents on TTAEnvironment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--agents", nargs="+", choices=ALL_AGENTS, default=HEURISTIC_AGENTS,
        help="Agents to evaluate.",
    )
    parser.add_argument(
        "--configs", nargs="+",
        type=scenario_arg,
        default=["smartphone_medium_load"],
        help="Scenario names (see configs/) or paths to scenario .json files.",
    )
    parser.add_argument(
        "--runs", type=int, default=30,
        help="Number of independent episodes per (agent, config) combination.",
    )
    parser.add_argument(
        "--ppo-models", nargs="+", default=[], metavar="CONFIG:PATH",
        help=(
            "Config-specific PPO model paths, one per config, as CONFIG:PATH pairs "
            "(e.g. smartphone_low_load:demo/logs/smartphone_low_load_lstm_full_sAll_seed0/final). "
            "Required for every config when ppo is in --agents."
        ),
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Base seed. Run i uses seed base_seed + i.",
    )
    parser.add_argument(
        "--scheduling-stages", type=int, nargs="+", default=None, metavar="STAGE",
        help=(
            "1-indexed stage numbers the agent controls "
            "(e.g. --scheduling-stages 3 4). Must match the training configuration."
        ),
    )
    parser.add_argument(
        "--setup-coef", type=float, default=None,
        help=(
            "Cross-type changeover penalty coefficient "
            "(normalised by MAX_TIME). Must match the training configuration."
        ),
    )
    parser.add_argument(
        "--failure-prob", type=float, default=None,
        help=(
            "Override machine failure probability (e.g. 0.0 for deterministic "
            "evaluation). Must match the training configuration."
        ),
    )
    parser.add_argument(
        "--obs-features", nargs="+", default=None, metavar="FEATURE",
        help=(
            "Observation features to pass to TTAEnvironment. Must match the features "
            "used during PPO training (e.g. --obs-features product_id recycle_prob "
            "remaining_pipeline_time machine_last_product global). "
            "Heuristic agents ignore obs features; only required for PPO evaluation."
        ),
    )
    parser.add_argument(
        "--out-dir", default="demo/results",
        help="Output directory for CSV files.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()
    base_out_dir = Path(args.out_dir)

    # Parse --ppo-models into {config: path}
    ppo_model_map: dict[str, str] = {}
    for entry in args.ppo_models:
        if ":" not in entry:
            raise SystemExit(f"Invalid --ppo-models entry {entry!r}. Expected CONFIG:PATH format.")
        config_key, model_path = entry.split(":", 1)
        ppo_model_map[config_key] = model_path

    if "ppo" in args.agents:
        missing = [c for c in args.configs if Path(c).stem not in ppo_model_map]
        if missing:
            raise SystemExit(
                f"--ppo-models is missing entries for: {missing}. "
                "Provide one CONFIG:PATH per evaluated config."
            )

    for config in args.configs:
        config_name = Path(config).stem   # labels output files and --ppo-models
        config_results: dict[str, list[dict]] = {}
        config_out_dir = base_out_dir / config_name
        config_out_dir.mkdir(parents=True, exist_ok=True)

        for agent_name in args.agents:
            print(f"\n{'=' * 60}")
            print(f"  Agent : {agent_name}  |  Config : {config_name}  |  Runs : {args.runs}")
            print(f"{'=' * 60}")

            ppo_path = ppo_model_map.get(config_name) if agent_name == "ppo" else None
            results = evaluate(
                agent_name, config, args.runs,
                ppo_model_path=ppo_path,
                base_seed=args.seed,
                obs_features=args.obs_features,
                args_scheduling_stages=args.scheduling_stages,
                args_setup_coef=args.setup_coef,
                args_failure_prob=args.failure_prob,
            )
            config_results[agent_name] = results

            _save_csv(results, config_out_dir / f"{agent_name}_{config_name}.csv")
            _print_summary(agent_name, config_name, results)

        # Per-config summary CSV
        _save_summary_csv(
            {(a, config_name): r for a, r in config_results.items()},
            config_out_dir / "summary.csv",
        )

        # Per-config Wilcoxon tests
        if "ppo" in args.agents and "ppo" in config_results:
            baselines = {a: config_results[a] for a in HEURISTIC_AGENTS if a in config_results}
            if baselines:
                rows = _wilcoxon_tests(config_results["ppo"], baselines, config_name)
                _save_csv(rows, config_out_dir / "wilcoxon.csv")

    print(f"\nDone. Results written to: {base_out_dir}/")


if __name__ == "__main__":
    main()
