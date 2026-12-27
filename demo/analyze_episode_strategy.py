#!/usr/bin/env python
"""
Episode-level strategy comparison: PPO vs SetupAwareSRPT.

Runs both agents on the same seeds and collects episode-level coordination
metrics that are invisible to per-decision analysis:

  total_setups        -- cross-type assignments per episode
  setup_rate          -- setups / total_assignments
  type_dedication     -- mean fraction of jobs matching each machine's dominant
                         type (1.0 = perfectly dedicated, about 0.33 = random
                         with 3 types)
  first_stage_share   -- fraction of assignments going to the first controlled stage
  post_failure_idle   -- mean time between the repair of an idle machine and its
                         next assignment (0 if this never happens)

All assignments and machines refer to the agent-controlled stages.

All metrics are computed per episode; the script prints mean ± std across seeds
and saves per-episode rows to <out_dir>/episode_strategy.csv.

Usage
-----
python demo/analyze_episode_strategy.py \\
    --config smartphone_failures_weibull_severe \\
    --ppo-model demo/logs/smartphone_failures_weibull_severe_lstm_full_sAll_seed0/final \\
    --episodes 10 \\
    --out-dir demo/results/episode_strategy/seed0
"""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

from HDRSEnv.manufactoring_env import TTAEnvironment
from HDRSEnv.config import load_config
from HDRSEnv.agents.PPOAgent import PPOAgent
from HDRSEnv.agents.SetupAwareSRPTAgent import SetupAwareSRPTAgent


# ---------------------------------------------------------------------------
# Episode runner with strategy tracking
# ---------------------------------------------------------------------------

class StrategyTracker:
    """Collects assignment and repair events during one episode."""

    def __init__(self, first_stage):
        self.first_stage = first_stage
        # Per-machine assignment history: machine label → [product_type, ...]
        self.machine_assignments: dict[str, list[int]] = defaultdict(list)
        self.total_setups = 0
        # Total assignments per controlled stage (1-indexed)
        self.stage_counts: dict[int, int] = defaultdict(int)
        self._failed: set[str] = set()                 # machines under repair
        self._repaired_at: dict[str, float] = {}       # idle since their repair
        self.post_failure_idle: list[float] = []

    def observe(self, env):
        """Call after every env.step(): record repairs and new assignments."""
        for sid in env._agent_stage_ids:
            for m in env.machine_Manager.get_machines_by_stage(f"S{sid}"):
                if m.is_failed:
                    self._failed.add(m.label)
                    self._repaired_at.pop(m.label, None)
                    continue
                if m.label in self._failed:
                    self._failed.remove(m.label)
                    # A machine with a paused job resumes it and is not idle.
                    if m.current_job is None or m.start_time == env.time:
                        self._repaired_at[m.label] = env.time

                if m.current_job is None or m.start_time != env.time:
                    continue
                # last_product_type still refers to the previously completed job.
                new_type = m.current_job.product_id
                if m.last_product_type not in (None, new_type):
                    self.total_setups += 1
                self.machine_assignments[m.label].append(new_type)
                self.stage_counts[sid] += 1
                if m.label in self._repaired_at:
                    self.post_failure_idle.append(env.time - self._repaired_at.pop(m.label))

    def summarise(self) -> dict:
        total_assignments = sum(self.stage_counts.values())
        setup_rate = self.total_setups / total_assignments if total_assignments else 0.0

        # Type dedication: per machine, fraction of assignments matching dominant type
        dedication_scores = [
            max(Counter(types).values()) / len(types)
            for types in self.machine_assignments.values()
        ]
        type_dedication = float(np.mean(dedication_scores)) if dedication_scores else 0.0

        first_stage_share = (self.stage_counts[self.first_stage] / total_assignments
                             if total_assignments else 0.0)

        pfi = float(np.mean(self.post_failure_idle)) if self.post_failure_idle else 0.0

        return {
            "total_assignments": total_assignments,
            "total_setups": self.total_setups,
            "setup_rate": round(setup_rate, 4),
            "type_dedication": round(type_dedication, 4),
            "first_stage_share": round(first_stage_share, 4),
            "post_failure_idle_mean": round(pfi, 2),
        }


def _run_episode_tracked(env, agent, seed, is_ppo=False):
    """Run the episode of ``seed`` and return its strategy metrics."""
    tracker = StrategyTracker(env._agent_stage_ids[0])
    obs, _ = env.reset(seed=seed)
    if is_ppo:
        agent.reset_lstm_state()

    total_reward = 0.0
    done = False

    while not done:
        action = agent.select_action(obs)
        if action is None:
            action = env.max_actions

        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        done = terminated or truncated
        tracker.observe(env)

    n_finished = len(env.job_manager.get_finished_jobs())
    strategy = tracker.summarise()
    strategy["total_reward"] = round(total_reward, 2)
    strategy["n_finished"] = n_finished
    return strategy


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def run_comparison(
    config_name: str,
    ppo_model_path: str,
    n_episodes: int,
    base_seed: int,
) -> list[dict]:
    cfg = load_config(config_name)

    ppo_agent = PPOAgent(cfg, model_path=ppo_model_path)

    rows = []
    for ep in range(n_episodes):
        seed = base_seed + ep

        # --- PPO ---
        ppo_stats = _run_episode_tracked(TTAEnvironment(cfg), ppo_agent, seed, is_ppo=True)

        # --- SetupAwareSRPT ---
        env_srpt = TTAEnvironment(cfg)
        srpt_stats = _run_episode_tracked(env_srpt, SetupAwareSRPTAgent(env_srpt), seed)

        rows.append({"agent": "ppo",       "episode": ep, "seed": seed, **ppo_stats})
        rows.append({"agent": "srpt_setup","episode": ep, "seed": seed, **srpt_stats})

        print(
            f"  Ep {ep+1:2d}  |  PPO n_finished={ppo_stats['n_finished']:3d} "
            f"setups={ppo_stats['total_setups']:3d} "
            f"dedication={ppo_stats['type_dedication']:.2f}  |  "
            f"SRPT n_finished={srpt_stats['n_finished']:3d} "
            f"setups={srpt_stats['total_setups']:3d} "
            f"dedication={srpt_stats['type_dedication']:.2f}"
        )

    return rows


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

METRICS = [
    "n_finished", "total_reward", "total_setups", "setup_rate",
    "type_dedication", "first_stage_share", "post_failure_idle_mean",
]


def _save_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Saved: {path}")


def _print_summary(rows: list[dict]) -> None:
    agents = ["ppo", "srpt_setup"]
    labels = {"ppo": "PPO", "srpt_setup": "SetupAwareSRPT"}

    print(f"\n{'=' * 70}")
    print(f"  {'Metric':<28} {'PPO':>14}  {'SetupAwareSRPT':>16}  {'Δ (PPO−SRPT)':>14}")
    print(f"  {'-' * 68}")

    for m in METRICS:
        vals = {}
        for ag in agents:
            v = [r[m] for r in rows if r["agent"] == ag]
            vals[ag] = (np.mean(v), np.std(v))
        mu_ppo, sd_ppo = vals["ppo"]
        mu_srpt, sd_srpt = vals["srpt_setup"]
        delta = mu_ppo - mu_srpt
        print(
            f"  {m:<28} {mu_ppo:>7.3f} ±{sd_ppo:>5.3f}  "
            f"{mu_srpt:>9.3f} ±{sd_srpt:>5.3f}  "
            f"{delta:>+14.3f}"
        )

    print(f"{'=' * 70}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Episode-level strategy comparison: PPO vs SetupAwareSRPT",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        choices=["smartphone_low_load", "smartphone_medium_load", "smartphone_high_load",
                 "smartphone_failures_poisson", "smartphone_failures_weibull",
                 "smartphone_failures_weibull_severe", "automotive_medium_load"],
        default="smartphone_failures_weibull_severe",
    )
    parser.add_argument("--ppo-model", required=True, metavar="PATH")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="demo/results/episode_strategy")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nEpisode-level strategy comparison over {args.episodes} episodes …\n")

    rows = run_comparison(
        config_name=args.config,
        ppo_model_path=args.ppo_model,
        n_episodes=args.episodes,
        base_seed=args.seed,
    )

    _save_csv(rows, out_dir / "episode_strategy.csv")
    _print_summary(rows)
    print(f"\nDone. Results written to: {out_dir}/")


if __name__ == "__main__":
    main()
