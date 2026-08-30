#!/usr/bin/env python
"""
Compare PPO assignment decisions against SetupAwareSRPT recommendations.

For every non-NOOP PPO action in each episode the script records:

  srpt_rank           -- rank of PPO's choice in SetupAwareSRPT ordering (0 = best)
  n_choices           -- number of valid (non-NOOP) actions available
  same_type_ppo       -- 1 if PPO assigns to a machine with job's type already loaded
  same_type_srpt_top  -- 1 if SetupAwareSRPT's top choice would be same_type
  machine_age_assigned-- normalised age of the machine PPO assigns to  (age/MAX_TIME)
  machine_age_max     -- max normalised age across all scheduling-stage machines
  is_deviation        -- 1 if PPO != SetupAwareSRPT top choice

Outputs
-------
<out_dir>/decisions.csv  -- raw per-decision log
<out_dir>/summary.csv    -- aggregated statistics (agreement rate, rank dist, etc.)

Printed summary includes:
  - overall agreement / deviation rate
  - rank distribution (how often PPO picks rank 0, 1, 2, …)
  - deviation rate conditioned on machine_age_max quartile
  - same_type assignment rate: PPO vs SetupAwareSRPT

Usage
-----
python demo/analyze_ppo_decisions.py \\
    --config smartphone_failures_weibull_severe \\
    --ppo-model demo/logs/smartphone_failures_weibull_severe_seed0/best \\
    --episodes 10 \\
    --out-dir demo/results/decision_analysis/seed0
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from HDRSEnv.manufactoring_env import TTAEnvironment
from HDRSEnv.config import load_config
from agents.PPOAgent import PPOAgent


# ---------------------------------------------------------------------------
# Internal helpers (mirror SetupAwareSRPTAgent logic without importing it)
# ---------------------------------------------------------------------------

def _setup_cost(env, machine, job, stage_id):
    """Sequence-dependent setup cost for assigning job to machine at stage_id."""
    from_p = (
        machine.last_product_type
        if machine.last_product_type is not None
        else job.product_id   # cold start: no penalty
    )
    return env.job_manager._setup_time_matrix[from_p, job.product_id, stage_id]


def _srpt_key(env, stage_label, job_idx):
    """
    SetupAwareSRPT sort key for (stage_label, job_idx):
        setup(best_machine → job) + base_proc(job, stage) + remaining_pipeline(job, next_stage)
    Returns np.inf if the action is infeasible.
    """
    stage_id = int(stage_label[1:]) - 1
    queue = env.job_manager.get_queue(stage_label)
    if job_idx >= len(queue):
        return np.inf
    job = queue[job_idx]
    machines = env.machine_Manager.get_machines_by_stage(stage_label)
    avail = [m for m in machines if m.is_available()]
    if not avail:
        return np.inf
    best_m = min(avail, key=lambda m: _setup_cost(env, m, job, stage_id))
    setup = _setup_cost(env, best_m, job, stage_id)

    jm = env.job_manager
    stage_recov_prob = np.array(jm._stage_recovery_prob(np.arange(1, jm.N + 1), stage_id))
    raw = np.sum(job.new_part_prob * job.cfg["proc_time_new"][stage_id])
    rec = np.sum(job.recycle_prob * stage_recov_prob * job.cfg["proc_time_recycled"][stage_id])
    base_proc = raw + rec

    remaining = jm.get_remaining_pipeline_time(job, from_stage_k=stage_id + 1)
    return setup + base_proc + remaining


def _assigned_machine_info(env, stage_label, job_idx):
    """
    Return (normalised_age, same_type) for the machine the env would assign
    (minimum setup cost), mirroring the env's auto-assignment logic.
    """
    stage_id = int(stage_label[1:]) - 1
    queue = env.job_manager.get_queue(stage_label)
    if job_idx >= len(queue):
        return 0.0, 0
    job = queue[job_idx]
    machines = env.machine_Manager.get_machines_by_stage(stage_label)
    avail = [m for m in machines if m.is_available()]
    if not avail:
        return 0.0, 0
    best_m = min(avail, key=lambda m: _setup_cost(env, m, job, stage_id))
    age = getattr(best_m, "age_since_repair", 0.0) / env.max_time
    same_type = int(
        best_m.last_product_type is None
        or best_m.last_product_type == job.product_id
    )
    return age, same_type


def _max_machine_age(env, sched_stage_ids):
    """Max normalised age across all machines at the scheduling stages."""
    max_age = 0.0
    for sid in sched_stage_ids:
        for m in env.machine_Manager.get_machines_by_stage(f"S{sid}"):
            age = getattr(m, "age_since_repair", 0.0) / env.max_time
            if age > max_age:
                max_age = age
    return max_age


# ---------------------------------------------------------------------------
# Core analysis loop
# ---------------------------------------------------------------------------

def run_analysis(
    config_name: str,
    ppo_model_path: str,
    n_episodes: int,
    base_seed: int,
    ppo_model_type: str = "lstm",
) -> list[dict]:
    """
    Run n_episodes evaluation episodes with PPO and return a list of per-decision
    records (one entry per non-NOOP assignment action).
    """
    cfg = load_config(config_name)
    sched_stage_ids = cfg.get("scheduling_stages", list(range(1, 5)))

    ppo_agent = PPOAgent(cfg, model_path=ppo_model_path, model_type=ppo_model_type)

    decisions = []

    for ep in range(n_episodes):
        seed = base_seed + ep
        env = TTAEnvironment(cfg, seed=seed)
        obs, _ = env.reset(seed=seed)
        ppo_agent.reset_lstm_state()

        done = False
        while not done:
            action = ppo_agent.select_action(obs)
            if action is None:
                action = env.max_actions  # NOOP

            action_lookup = env.get_action_lookup()

            # Only analyse real assignment steps
            if action < len(action_lookup):
                stage_label, job_idx = action_lookup[action]

                if stage_label != "NOOP":
                    mask = env.get_action_mask()

                    # Collect all valid non-NOOP actions
                    valid = [
                        (i, action_lookup[i])
                        for i in range(len(action_lookup))
                        if mask[i] and action_lookup[i][0] != "NOOP"
                    ]

                    # Sort by SetupAwareSRPT key (tie-break: queue position)
                    ranked = sorted(
                        valid,
                        key=lambda x: (_srpt_key(env, x[1][0], x[1][1]), x[1][1]),
                    )

                    ppo_choice = (stage_label, job_idx)

                    # PPO's rank in SetupAwareSRPT ordering
                    srpt_rank = next(
                        (i for i, (_, act) in enumerate(ranked) if act == ppo_choice),
                        len(ranked),
                    )

                    srpt_top = ranked[0][1] if ranked else None
                    is_deviation = int(ppo_choice != srpt_top)

                    # Machine features for PPO's choice
                    age_assigned, same_type_ppo = _assigned_machine_info(
                        env, stage_label, job_idx
                    )

                    # same_type for SetupAwareSRPT's top choice (for comparison)
                    if srpt_top is not None:
                        _, same_type_srpt = _assigned_machine_info(
                            env, srpt_top[0], srpt_top[1]
                        )
                    else:
                        same_type_srpt = 0

                    age_max = _max_machine_age(env, sched_stage_ids)

                    decisions.append({
                        "episode":              ep,
                        "time":                 env.time,
                        "stage":                stage_label,
                        "job_idx":              job_idx,
                        "srpt_rank":            srpt_rank,
                        "n_choices":            len(valid),
                        "same_type_ppo":        same_type_ppo,
                        "same_type_srpt_top":   same_type_srpt,
                        "machine_age_assigned": round(age_assigned, 4),
                        "machine_age_max":      round(age_max, 4),
                        "is_deviation":         is_deviation,
                    })

            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

        print(f"  Episode {ep + 1}/{n_episodes} done — {len(decisions)} decisions so far")

    return decisions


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


def _print_and_save_summary(decisions: list[dict], out_dir: Path) -> None:
    if not decisions:
        print("No decisions recorded.")
        return

    n = len(decisions)
    n_dev = sum(d["is_deviation"] for d in decisions)
    ranks = [d["srpt_rank"] for d in decisions]
    ages = [d["machine_age_max"] for d in decisions]

    print(f"\n{'=' * 60}")
    print(f"  Total assignment decisions   : {n}")
    print(f"  Agree with SetupAwareSRPT    : {n - n_dev:5d}  ({100*(n-n_dev)/n:.1f}%)")
    print(f"  Deviate from SetupAwareSRPT  : {n_dev:5d}  ({100*n_dev/n:.1f}%)")

    # Rank distribution
    max_rank = max(ranks)
    print(f"\n  Rank distribution (0 = SetupAwareSRPT best choice):")
    cap = min(6, max_rank + 1)
    for r in range(cap):
        cnt = sum(1 for x in ranks if x == r)
        bar = "#" * int(30 * cnt / n)
        print(f"    Rank {r}: {cnt:5d} ({100*cnt/n:5.1f}%)  {bar}")
    if max_rank >= cap:
        cnt = sum(1 for x in ranks if x >= cap)
        print(f"    Rank {cap}+: {cnt:5d} ({100*cnt/n:5.1f}%)")

    # Deviation rate by machine_age_max quartile
    q25, q50, q75 = np.percentile(ages, [25, 50, 75])
    print(f"\n  Deviation rate by machine_age_max quartile:")
    print(f"  (quartile boundaries: {q25:.2f} / {q50:.2f} / {q75:.2f})")
    for label, lo, hi in [
        ("Q1 (youngest)", 0.0,  q25),
        ("Q2",            q25,  q50),
        ("Q3",            q50,  q75),
        ("Q4 (oldest)",   q75,  1.01),
    ]:
        subset = [d for d in decisions if lo <= d["machine_age_max"] < hi]
        if subset:
            rate = 100 * sum(d["is_deviation"] for d in subset) / len(subset)
            print(f"    {label:22s}: {rate:5.1f}%  (n={len(subset)})")

    # same_type comparison
    st_ppo  = 100 * sum(d["same_type_ppo"]      for d in decisions) / n
    st_srpt = 100 * sum(d["same_type_srpt_top"]  for d in decisions) / n
    print(f"\n  same_type assignment rate:")
    print(f"    PPO              : {st_ppo:.1f}%")
    print(f"    SetupAwareSRPT   : {st_srpt:.1f}%")
    print(f"{'=' * 60}")

    # Save summary CSV
    q_labels = ["Q1", "Q2", "Q3", "Q4"]
    q_bounds = [(0.0, q25), (q25, q50), (q50, q75), (q75, 1.01)]
    summary_rows = [
        {"metric": "n_decisions",          "value": n},
        {"metric": "agreement_rate",       "value": round((n - n_dev) / n, 4)},
        {"metric": "deviation_rate",       "value": round(n_dev / n, 4)},
        {"metric": "same_type_ppo",        "value": round(st_ppo / 100, 4)},
        {"metric": "same_type_srpt_top",   "value": round(st_srpt / 100, 4)},
    ]
    for r in range(cap):
        cnt = sum(1 for x in ranks if x == r)
        summary_rows.append({"metric": f"rank_{r}_rate", "value": round(cnt / n, 4)})
    for ql, (lo, hi) in zip(q_labels, q_bounds):
        subset = [d for d in decisions if lo <= d["machine_age_max"] < hi]
        if subset:
            rate = sum(d["is_deviation"] for d in subset) / len(subset)
            summary_rows.append({"metric": f"dev_rate_{ql}", "value": round(rate, 4)})

    _save_csv(summary_rows, out_dir / "summary.csv")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyse PPO decisions vs SetupAwareSRPT",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        choices=["smartphone_low_load", "smartphone_medium_load", "smartphone_high_load",
                 "smartphone_failures_poisson", "smartphone_failures_weibull",
                 "smartphone_failures_weibull_severe", "automotive_medium_load"],
        default="smartphone_failures_weibull_severe",
        help="Environment configuration.",
    )
    parser.add_argument(
        "--ppo-model", required=True, metavar="PATH",
        help="Path to the RLlib PPO checkpoint directory (the 'best' folder).",
    )
    parser.add_argument(
        "--episodes", type=int, default=10,
        help="Number of evaluation episodes to analyse.",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Base seed. Episode i uses seed base_seed + i.",
    )
    parser.add_argument(
        "--ppo-model-type", choices=["lstm", "attention"], default="lstm",
        help="Model architecture of the checkpoint.",
    )
    parser.add_argument(
        "--out-dir", default="demo/results/decision_analysis",
        help="Output directory for CSV files.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nAnalysing PPO decisions on config '{args.config}' over {args.episodes} episodes …")

    decisions = run_analysis(
        config_name=args.config,
        ppo_model_path=args.ppo_model,
        n_episodes=args.episodes,
        base_seed=args.seed,
        ppo_model_type=args.ppo_model_type,
    )

    _save_csv(decisions, out_dir / "decisions.csv")
    _print_and_save_summary(decisions, out_dir)

    print(f"\nDone. Results written to: {out_dir}/")


if __name__ == "__main__":
    main()
