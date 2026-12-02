"""
Reward diagnosis replay (paper Table tab:reward-diagnosis).

Runs SetupAwareSRPT and IteratedGreedy on identical episode seeds and records the
reward each collects under the two rank-reward formulations:

  * single-step rank  (config ``smartphone_medium_load``,          stage_reward_sequence_horizon = 1)
  * sequence rank     (config ``smartphone_seqreward``, stage_reward_sequence_horizon = 3)

The two configs differ only in the horizon, so throughput (``n_finished``) is identical
per episode and the reward columns are directly comparable. No training and no Ray are
needed: both policies are heuristics.

Usage:
    python demo/reward_diagnosis.py --runs 30 --out-dir results/reward_diagnosis
"""
import argparse
import csv
import statistics as st
import sys
from pathlib import Path

from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from HDRSEnv.manufactoring_env import TTAEnvironment
from HDRSEnv.config import load_config
from agents.SetupAwareSRPTAgent import SetupAwareSRPTAgent
from agents.IteratedGreedyAgent import IteratedGreedyAgent

AGENTS = {"srpt_setup": SetupAwareSRPTAgent, "iterated_greedy": IteratedGreedyAgent}
FORMULATIONS = {"single_step": "smartphone_medium_load", "sequence_H3": "smartphone_seqreward"}


def run_episode(config_name, agent_cls, seed):
    env = TTAEnvironment(load_config(config_name), seed=seed)
    obs, _ = env.reset(seed=seed)
    agent = agent_cls(env)
    total, done = 0.0, False
    while not done:
        action = agent.select_action(obs)
        if action is None:
            action = env.max_actions
        obs, reward, terminated, truncated, _ = env.step(action)
        total += reward
        done = terminated or truncated
    return total, len(env.job_manager.get_finished_jobs())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="results/reward_diagnosis")
    args = ap.parse_args()

    rows = []
    for agent_name, cls in AGENTS.items():
        for form, cfg in FORMULATIONS.items():
            for i in range(args.runs):
                reward, n_fin = run_episode(cfg, cls, args.seed + i)
                rows.append({"agent": agent_name, "formulation": form, "config": cfg,
                             "episode": i, "seed": args.seed + i,
                             "total_reward": reward, "n_finished": n_fin})
            print(f"done {agent_name} {form}", flush=True)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "reward_diagnosis.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def col(agent, form, key):
        return [r[key] for r in rows if r["agent"] == agent and r["formulation"] == form]

    print(f"\n{'agent':16s} {'single-step':>12s} {'sequence H=3':>13s} {'n_finished':>11s}")
    for a in AGENTS:
        print(f"{a:16s} {st.mean(col(a, 'single_step', 'total_reward')):12.0f} "
              f"{st.mean(col(a, 'sequence_H3', 'total_reward')):13.0f} "
              f"{st.mean(col(a, 'single_step', 'n_finished')):11.1f}")
    for form in FORMULATIONS:
        sa, ig = col("srpt_setup", form, "total_reward"), col("iterated_greedy", form, "total_reward")
        print(f"{form}: SA - IG reward = {st.mean(sa) - st.mean(ig):.0f}, "
              f"paired Wilcoxon p = {wilcoxon(sa, ig).pvalue:.2g}, "
              f"SA ahead in {sum(x > y for x, y in zip(sa, ig))}/{len(sa)} episodes")
    sa, ig = col("srpt_setup", "single_step", "n_finished"), col("iterated_greedy", "single_step", "n_finished")
    print(f"n_finished: IG - SA = {st.mean(ig) - st.mean(sa):.1f}, p = {wilcoxon(ig, sa).pvalue:.2g}")
    same = col("srpt_setup", "single_step", "n_finished") == col("srpt_setup", "sequence_H3", "n_finished")
    print("throughput identical across formulations (SA):", same)


if __name__ == "__main__":
    main()
