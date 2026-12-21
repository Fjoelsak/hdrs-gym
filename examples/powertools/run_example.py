#!/usr/bin/env python
"""
Evaluate the non-learned agents on the power-tool remanufacturing scenario.

Shows how a user-defined plant and scenario (the two JSON files next to this
script) are loaded with ``load_config`` and evaluated with the episode loop
and metrics of ``demo/evaluation.py``.

Usage
-----
python examples/powertools/run_example.py --runs 30 --out example.csv
python examples/powertools/run_example.py --runs 5 --set arrival_rate=0.09
python examples/powertools/run_example.py --gantt gantt.png --gantt-horizon 480 --gantt-seed 2
"""

import argparse
import csv
import json
import statistics as st
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT / "demo"))

from HDRSEnv.config import load_config  # noqa: E402
from HDRSEnv.manufactoring_env import TTAEnvironment  # noqa: E402
from evaluation import HEURISTIC_AGENTS, _build_agent, _run_episode  # noqa: E402


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--scenario", default=str(_HERE / "scenario_powertools.json"),
                   help="Scenario JSON file (plant path resolved relative to it)")
    p.add_argument("--agents", nargs="+", default=HEURISTIC_AGENTS, choices=HEURISTIC_AGENTS)
    p.add_argument("--runs", type=int, default=30, help="Episodes per agent (seeds 0..runs-1)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="Override scenario values, e.g. arrival_rate=0.09 (values parsed as JSON)")
    p.add_argument("--out", default=None, help="Optional CSV file for the per-episode metrics")
    p.add_argument("--gantt", default=None,
                   help="Instead of evaluating, run iterated greedy once and save a Gantt chart here")
    p.add_argument("--gantt-horizon", type=float, default=480.0, help="Simulated minutes for --gantt")
    p.add_argument("--gantt-seed", type=int, default=2, help="Seed for --gantt")
    return p.parse_args()


def _load(args) -> dict:
    cfg = load_config(args.scenario)
    for item in args.set:
        key, value = item.split("=", 1)
        cfg[key] = json.loads(value)
    return cfg


def _evaluate(cfg: dict, args) -> None:
    rows = []
    for name in args.agents:
        for seed in range(args.runs):
            env = TTAEnvironment(cfg, seed=seed)
            obs, info = env.reset(seed=seed)
            rows.append({"agent": name, "seed": seed,
                         **_run_episode(env, _build_agent(name, env, seed=seed), obs, info)})
        finished = [r["n_finished"] for r in rows if r["agent"] == name]
        lead = [r["mean_lead_time"] for r in rows if r["agent"] == name]
        print(f"{name:16s} finished {st.mean(finished):6.1f} +- {st.pstdev(finished):4.1f}   "
              f"mean lead time {st.mean(lead):6.1f} +- {st.pstdev(lead):5.1f} min", flush=True)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def _gantt(cfg: dict, args) -> None:
    import matplotlib
    matplotlib.use("Agg")

    cfg["MAX_TIME"] = args.gantt_horizon
    env = TTAEnvironment(cfg, seed=args.gantt_seed)
    obs, info = env.reset(seed=args.gantt_seed)
    agent = _build_agent("iterated_greedy", env)
    done = False
    while not done:
        obs, _, terminated, truncated, info = env.step(agent.select_action(obs))
        done = terminated or truncated
    env.render().savefig(args.gantt, bbox_inches="tight", dpi=300)
    print("written", args.gantt)


def main() -> None:
    args = _parse_args()
    cfg = _load(args)
    if args.gantt:
        _gantt(cfg, args)
    else:
        _evaluate(cfg, args)


if __name__ == "__main__":
    main()
