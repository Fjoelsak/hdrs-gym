"""Learning curve comparison for the machine_age ablation study (5 seeds each).

Run 38a (with machine_age, from scratch) vs Run 38b (without machine_age, from scratch)
on dynamic_medium_weibull_high.  Mean ± std band across seeds, plus individual curves
at low alpha.  SetupAwareSRPT and SRPT shown as horizontal reference lines.
"""

import csv
import os
import matplotlib.pyplot as plt
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE_LOGS = f"{_HERE}/training_logs"
EVAL_DIR_38A = f"{_HERE}/eval/run38a_seed0/dynamic_medium_weibull_high/summary.csv"
OUT = f"{_HERE}/figures/run38_ablation_learning_curves.png"
WINDOW = 5

# --- Training log paths ---
_38B_TAG = "dynamic_medium_weibull_high_lstm_ept_glo_machine_is_failed_mlp_pid_rcp_remaining_pipeline_rank_rpt_same_type_wt_s34"

RUNS = {
    "38a": {
        "label": "PPO with machine_age",
        "color": "royalblue",
        "paths": [
            f"{BASE_LOGS}/38a_dynamic_medium_weibull_high_s34/dynamic_medium_weibull_high_lstm_full_s34_seed{s}/training_log.csv"
            for s in range(5)
        ],
    },
    "38b": {
        "label": "PPO without machine_age",
        "color": "crimson",
        "paths": [
            # Seeds 0-1: retrained with correct features (v2 directory)
            f"{BASE_LOGS}/38b_dynamic_medium_weibull_high_no_age_s34_v2/{_38B_TAG}_seed0/training_log.csv",
            f"{BASE_LOGS}/38b_dynamic_medium_weibull_high_no_age_s34_v2/{_38B_TAG}_seed1/training_log.csv",
            # Seeds 2-4: original directory (already correct features)
            f"{BASE_LOGS}/38b_dynamic_medium_weibull_high_no_age_s34/{_38B_TAG}_seed2/training_log.csv",
            f"{BASE_LOGS}/38b_dynamic_medium_weibull_high_no_age_s34/{_38B_TAG}_seed3/training_log.csv",
            f"{BASE_LOGS}/38b_dynamic_medium_weibull_high_no_age_s34/{_38B_TAG}_seed4/training_log.csv",
        ],
    },
}

BASELINE_STYLE = {
    "srpt_setup": ("SetupAwareSRPT", "darkgreen",  "--", 2.0),
    "srpt":       ("SRPT",           "darkorange", "--", 1.8),
}


def load_training_log(path):
    steps, rew = [], []
    if not os.path.exists(path):
        return np.array(steps), np.array(rew)
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["ep_rew_mean"] not in ("nan", ""):
                steps.append(int(r["timesteps_total"]) / 1e6)
                rew.append(float(r["ep_rew_mean"]))
    return np.array(steps), np.array(rew)


def load_baselines():
    bl = {}
    if not os.path.exists(EVAL_DIR_38A):
        return bl
    with open(EVAL_DIR_38A) as f:
        for r in csv.DictReader(f):
            if r["agent"] != "ppo":
                bl[r["agent"]] = float(r["total_reward_mean"])
    return bl


def smooth(y, window=WINDOW):
    result = np.full_like(y, np.nan)
    for i in range(len(y)):
        lo = max(0, i - window // 2)
        hi = min(len(y), i + window // 2 + 1)
        result[i] = np.mean(y[lo:hi])
    return result


fig, ax = plt.subplots(figsize=(11, 6))
fig.suptitle(
    "Run 38 — machine_age ablation (5 seeds)  |  dynamic_medium_weibull_high, Weibull $\\beta$=3.0/$\\eta$=500",
    fontsize=13, fontweight="bold",
)

# Baseline reference lines
bl = load_baselines()
for agent, (label, color, ls, lw) in BASELINE_STYLE.items():
    val = bl.get(agent)
    if val is not None:
        ax.axhline(val, color=color, ls=ls, lw=lw, alpha=0.85,
                   label=f"{label} ({val:.0f})")

# Plot per-run learning curves with mean ± std band
for run_id, rcfg in RUNS.items():
    all_rew = []
    min_len = None
    for path in rcfg["paths"]:
        steps, rew = load_training_log(path)
        if len(steps) == 0:
            continue
        rew_s = smooth(rew)
        all_rew.append(rew_s)
        ax.plot(steps, rew_s, color=rcfg["color"], lw=0.6, alpha=0.15)
        if min_len is None:
            min_len = len(steps)
            common_steps = steps
        else:
            min_len = min(min_len, len(steps))

    if not all_rew:
        continue

    # Truncate to common length for mean/std
    mat = np.array([r[:min_len] for r in all_rew])
    mean = mat.mean(axis=0)
    std = mat.std(axis=0)
    x = common_steps[:min_len]

    ax.plot(x, mean, color=rcfg["color"], lw=2.5,
            label=f"{rcfg['label']} (mean {mean[-1]:.0f}, n={len(all_rew)} seeds)")
    ax.fill_between(x, mean - std, mean + std, color=rcfg["color"], alpha=0.15)

ax.set_xlabel("Timesteps (M)", fontsize=11)
ax.set_ylabel("Episode Reward (mean)", fontsize=11)
ax.set_ylim(bottom=0)
ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUT, dpi=150)
print(f"Saved to {OUT}")
