"""Paired Wilcoxon signed-rank tests on n_finished (PPO vs each heuristic).

The evaluation pipeline (``demo/evaluation.py``) only tests ``total_reward``.
The paper additionally reports throughput (``n_finished``) as the primary
objective, so the corresponding significance tests are computed here from the
per-episode CSVs that ``evaluation.py`` already wrote.

Episodes are paired by environment seed: run *i* of every agent uses the same
seed, which is what makes the signed-rank (paired) test applicable.

Some evaluation directories hold only the PPO results (the baselines were run
once per configuration instead of per seed). Because the heuristics are
deterministic and evaluated on the same seeds, their per-episode results are
identical across those directories, so ``--baseline-dir`` may point at any
directory of the same configuration that does contain them.

Usage:
    python results/wilcoxon_n_finished.py <eval_dir> [<eval_dir> ...]
                                               [--baseline-dir <dir>]

    e.g. python results/wilcoxon_n_finished.py \
             results/eval/run39_seed0/medium

Writes ``wilcoxon_n_finished.csv`` next to the input CSVs and prints a summary.
"""

import csv
import sys
from pathlib import Path

from scipy import stats

BASELINES = ["random", "fifo", "spt", "srpt", "srpt_setup"]
METRIC = "n_finished"


def load_metric(csv_path, metric=METRIC):
    """Return (values, seeds) for one agent, ordered by the ``run`` column."""
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: int(r["run"]))
    return [float(r[metric]) for r in rows], [r["seed"] for r in rows]


def analyse(eval_dir, baseline_dir=None):
    eval_dir = Path(eval_dir)
    config = eval_dir.name

    ppo_path = eval_dir / f"ppo_{config}.csv"
    if not ppo_path.exists():
        print(f"  skip: no PPO results in {eval_dir}")
        return None

    ppo_vals, ppo_seeds = load_metric(ppo_path)
    rows = []

    for base in BASELINES:
        base_path = eval_dir / f"{base}_{config}.csv"
        if not base_path.exists() and baseline_dir is not None:
            base_path = Path(baseline_dir) / f"{base}_{config}.csv"
        if not base_path.exists():
            continue

        base_vals, base_seeds = load_metric(base_path)
        n = min(len(ppo_vals), len(base_vals))
        if ppo_seeds[:n] != base_seeds[:n]:
            print(f"  warning: seeds differ for {base} — pairing may be invalid")

        diffs = [p - b for p, b in zip(ppo_vals[:n], base_vals[:n])]
        mean_diff = sum(diffs) / n

        # zero_method="wilcoxon" drops zero differences, matching the convention
        # used by evaluation.py; identical vectors have no testable difference.
        if all(d == 0 for d in diffs):
            stat, p = float("nan"), float("nan")
        else:
            stat, p = stats.wilcoxon(ppo_vals[:n], base_vals[:n])

        rows.append({
            "config": config,
            "baseline": base,
            "metric": METRIC,
            "n_pairs": n,
            "ppo_mean": round(sum(ppo_vals[:n]) / n, 2),
            "baseline_mean": round(sum(base_vals[:n]) / n, 2),
            "mean_diff": round(mean_diff, 2),
            "statistic": stat,
            "p_value": p,
            "significant_alpha05": bool(p < 0.05) if p == p else False,
        })

    if not rows:
        print(f"  skip: no baseline results for {eval_dir}")
        return None

    out_path = eval_dir / "wilcoxon_n_finished.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{eval_dir}")
    print(f"  {'baseline':14}{'PPO':>8}{'base':>8}{'diff':>8}{'p':>12}  sig")
    for r in rows:
        print(f"  {r['baseline']:14}{r['ppo_mean']:8.1f}{r['baseline_mean']:8.1f}"
              f"{r['mean_diff']:+8.1f}{r['p_value']:12.2e}  "
              f"{'yes' if r['significant_alpha05'] else 'no'}")
    print(f"  -> {out_path}")
    return rows


if __name__ == "__main__":
    args = sys.argv[1:]
    baseline_dir = None
    if "--baseline-dir" in args:
        i = args.index("--baseline-dir")
        baseline_dir = args[i + 1]
        args = args[:i] + args[i + 2:]
    if not args:
        print(__doc__)
        sys.exit(1)
    for d in args:
        analyse(d, baseline_dir)
