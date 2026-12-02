"""Eval summary bar chart for the machine_age ablation study (5 seeds each).

Compares finished jobs (mean +/- std, 30 eval runs) across all agents under
Weibull high failures:
  heuristics: Random, FIFO, SPT, SRPT, SetupAwareSRPT
  PPO with machine_age (run 38a, 5 seeds aggregated)
  PPO without machine_age (run 38b, 5 seeds aggregated)

The run identifiers are internal bookkeeping and deliberately do not appear
in the figure itself.

Renders two variants, since one \\includegraphics width cannot serve both
targets at once: the current single-column preprint (5.42in \\textwidth, 12pt
body text) and the eventual two-column journal layout (one column is about
3.3in, 10pt body text). Each is rendered at its own target width with a font
size calibrated to that target's body text, rather than derived from the
other by a width ratio, which would over- or under-scale the labels relative
to the surrounding caption.

Writes:
    results/figures/run38-ablation-eval.pdf           preprint variant (used by main.tex now)
    results/figures/run38-ablation-eval-journal.pdf   journal variant (swap in at 5p,twocolumn)
    results/run38-ablation-eval-preprint.png / -journal.png  for inspection
"""

import csv
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

import os
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
EVAL_BASE = f"{BASE_DIR}/eval"
OUT_DIR   = f"{BASE_DIR}/figures"
CFG       = "dynamic_medium_weibull_high"


def load_summary(path):
    """Return {agent: (mean, std)} for n_finished from a summary.csv."""
    result = {}
    if not os.path.exists(path):
        return result
    with open(path) as f:
        for r in csv.DictReader(f):
            result[r["agent"]] = (
                float(r["n_finished_mean"]),
                float(r["n_finished_std"]),
            )
    return result


def load_ppo_per_seed(run_prefix, n_seeds=5):
    """Load per-run n_finished for PPO from individual seed eval CSVs."""
    all_values = []
    for s in range(n_seeds):
        csv_path = f"{EVAL_BASE}/{run_prefix}_seed{s}/{CFG}/ppo_{CFG}.csv"
        if not os.path.exists(csv_path):
            continue
        with open(csv_path) as f:
            for r in csv.DictReader(f):
                all_values.append(float(r["n_finished"]))
    return np.array(all_values)


def load_iterated_greedy(eta="500", beta="3.0"):
    """Per-episode n_finished for iterated greedy under one failure setting.

    IG was run in a separate sweep from the ablation runs, so it comes from
    failure_stress_heuristics.csv rather than the per-seed eval directories,
    and covers 12 episodes rather than 30.
    """
    path = os.path.join(os.path.dirname(EVAL_BASE),
                        "failure_stress_heuristics.csv")
    values = []
    if not os.path.exists(path):
        return np.array(values)
    with open(path) as f:
        for r in csv.DictReader(f):
            if (r["agent"] == "iterated_greedy"
                    and r["weibull_eta"] == eta
                    and r["weibull_beta"] == beta):
                values.append(float(r["n_finished"]))
    return np.array(values)


# Heuristic baselines from 38a seed 0 (deterministic, same for all seeds)
ref = load_summary(f"{EVAL_BASE}/run38a_seed0/{CFG}/summary.csv")

# PPO results aggregated across all seeds (30 runs × 5 seeds = 150 values)
ppo_38a = load_ppo_per_seed("run38a")
ppo_38b = load_ppo_per_seed("run38b")

# The paper's reference method; without it the chart reads as if PPO led.
ig = load_iterated_greedy()

# Build bar data. Two-line labels keep bars narrow in both variants; the run
# identifiers stay out of the figure since the caption identifies the
# condition and internal run numbers mean nothing to a reader.
bars = [
    ("Random",           *ref.get("random",     (0, 0)), "lightgray"),
    ("FIFO",             *ref.get("fifo",       (0, 0)), "silver"),
    ("SPT",              *ref.get("spt",        (0, 0)), "steelblue"),
    ("SRPT",             *ref.get("srpt",       (0, 0)), "darkorange"),
    ("Setup-\nAwareSRPT", *ref.get("srpt_setup", (0, 0)), "darkgreen"),
]

if len(ppo_38a) > 0:
    bars.append(("PPO\nwith age", ppo_38a.mean(), ppo_38a.std(), "royalblue"))
if len(ppo_38b) > 0:
    bars.append(("PPO\nno age", ppo_38b.mean(), ppo_38b.std(), "crimson"))
if len(ig) > 0:
    bars.append(("Iterated\nGreedy", ig.mean(), ig.std(), "#8B1A1A"))

labels = [b[0] for b in bars]
means  = [b[1] for b in bars]
stds   = [b[2] for b in bars]
colors = [b[3] for b in bars]

VARIANTS = {
    # name: (fig width in, fig height in, base font, xtick rotation, out stem)
    "preprint": (5.42, 3.0, 8.0, 0, "run38-ablation-eval"),
    "journal":  (3.3, 4.2, 6.7, 30, "run38-ablation-eval-journal"),
}


def render(variant_name):
    fig_w, fig_h, base_font, rotation, stem = VARIANTS[variant_name]
    tick_font = base_font * (7 / 8)
    value_font = base_font * (6.5 / 8)
    legend_font = base_font * (6.5 / 8)

    plt.rcParams.update({"font.size": base_font, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    x = np.arange(len(bars))
    bar_width = 0.65

    rects = ax.bar(x, means, bar_width, color=colors, alpha=0.85,
                   yerr=stds, capsize=2.5, error_kw={"elinewidth": 0.9, "ecolor": "black"})

    for rect, m, s in zip(rects, means, stds):
        if m > 0:
            ax.text(rect.get_x() + rect.get_width() / 2, m + s + 0.5, f"{m:.1f}",
                    ha="center", va="bottom", fontsize=value_font)

    n_heur = 5
    ax.axvline(n_heur - 0.5, color="gray", lw=0.8, ls=":")
    if len(ppo_38a) > 0 and len(ppo_38b) > 0:
        ax.axvline(n_heur + 0.5, color="gray", lw=0.8, ls=":")
    if len(ig) > 0:
        ax.axvline(len(bars) - 1.5, color="gray", lw=0.8, ls=":")

    ax.set_xticks(x)
    if rotation:
        ax.set_xticklabels(labels, fontsize=tick_font, rotation=rotation, ha="right")
    else:
        ax.set_xticklabels(labels, fontsize=tick_font)
    ax.set_ylabel("Finished jobs per episode")
    ax.set_ylim(bottom=140)
    ax.grid(True, axis="y", alpha=0.3)

    legend_patches = [
        mpatches.Patch(color="darkgreen",  label="SetupAwareSRPT (strongest rule)"),
        mpatches.Patch(color="royalblue",  label="PPO with machine_age"),
        mpatches.Patch(color="crimson",    label="PPO without machine_age"),
        mpatches.Patch(color="#8B1A1A",    label="IteratedGreedy (reference)"),
    ]
    if variant_name == "journal":
        ax.legend(handles=legend_patches, loc="upper center", fontsize=legend_font,
                  frameon=False, bbox_to_anchor=(0.5, -0.34), ncol=1)
    else:
        ax.legend(handles=legend_patches, loc="upper left", fontsize=legend_font,
                  frameon=False)

    plt.tight_layout()
    out_pdf = f"{OUT_DIR}/{stem}.pdf"
    out_png = f"{OUT_DIR}/run38-ablation-eval-{variant_name}.png"
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    print(f"Saved to {out_pdf} and {out_png}")
    plt.close(fig)


for variant_name in VARIANTS:
    render(variant_name)
