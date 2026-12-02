"""Grid search over the iterated greedy parameters (task B3 in the paper plan).

The paper's central comparison rests on IG outperforming the learned policy, so
the most likely reviewer objection is that the baseline was configured
arbitrarily -- which it was: horizon 6, 20 iterations, destruction size 2, none
of it tuned. This measures a grid so the paper can either report the tuned
setting or state that the reported one is not far off the best available.

Either outcome is usable. A tuned IG that does better strengthens the gap; one
that does not shows the reported configuration was not cherry-picked.

Runs locally -- IG is a heuristic and needs no Ray. Configurations are
independent, so they are evaluated in parallel across cores.

Usage:
    python results/tune_iterated_greedy.py [--episodes 12] [--workers 8]
                                                [--config medium]
"""

import argparse
import csv
import itertools
import statistics as st
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO_ROOT))

HORIZONS = [3, 4, 6, 8]
ITERATIONS = [10, 20, 40]
DESTRUCTION = 2


def evaluate(params):
    """Run one IG configuration; returns (horizon, iterations, throughputs, seconds)."""
    horizon, iterations, config_name, episodes = params

    # Imported inside the worker: these pull in the environment, which should
    # not be constructed in the parent process before forking.
    from HDRSEnv.manufactoring_env import TTAEnvironment
    from HDRSEnv.config import load_config
    from agents.IteratedGreedyAgent import IteratedGreedyAgent

    cfg = load_config(config_name)
    cfg["scheduling_stages"] = [3, 4]

    started = time.time()
    finished = []
    for run in range(episodes):
        env = TTAEnvironment(cfg)
        obs, info = env.reset(seed=100 + run)
        agent = IteratedGreedyAgent(env, horizon=horizon, iterations=iterations,
                                    destruction_size=DESTRUCTION)
        done = False
        while not done:
            action = agent.select_action(obs)
            if action is None:
                action = env.max_actions
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        finished.append(len(env.job_manager.get_finished_jobs()))

    return horizon, iterations, finished, time.time() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--config", default="medium")
    parser.add_argument("--out", default="results/ig_tuning.csv")
    args = parser.parse_args()

    grid = [(h, i, args.config, args.episodes)
            for h, i in itertools.product(HORIZONS, ITERATIONS)]
    print(f"{len(grid)} configurations x {args.episodes} episodes on "
          f"'{args.config}', {args.workers} workers\n")
    print(f"{'horizon':>8}{'iters':>7}{'n_finished':>14}{'s/episode':>12}")

    rows, results = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for horizon, iterations, finished, seconds in pool.map(evaluate, grid):
            mean = st.mean(finished)
            sd = st.stdev(finished) if len(finished) > 1 else 0.0
            results.append((mean, horizon, iterations))
            print(f"{horizon:8d}{iterations:7d}{mean:9.1f} ±{sd:4.1f}"
                  f"{seconds / args.episodes:12.1f}", flush=True)
            for episode, value in enumerate(finished):
                rows.append([horizon, iterations, DESTRUCTION, episode, value])

    # Never clobber an existing grid: a second run would otherwise destroy the
    # per-episode data of the first, which is what happened on 2026-08-21.
    out = _REPO_ROOT / args.out
    if out.exists():
        stem, suffix = out.stem, out.suffix
        n = 2
        while out.with_name(f"{stem}_run{n}{suffix}").exists():
            n += 1
        out = out.with_name(f"{stem}_run{n}{suffix}")
        print(f"\n{_REPO_ROOT / args.out} exists -- writing {out.name} instead")

    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["horizon", "iterations", "destruction_size",
                         "episode", "n_finished"])
        writer.writerows(rows)

    best_mean, best_h, best_i = max(results)
    reported = next((m for m, h, i in results if h == 6 and i == 20), None)
    print(f"\nbest: horizon={best_h}, iterations={best_i} -> {best_mean:.1f} jobs")
    if reported is not None:
        print(f"reported setting (6, 20): {reported:.1f} jobs "
              f"({best_mean - reported:+.1f} below best)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
