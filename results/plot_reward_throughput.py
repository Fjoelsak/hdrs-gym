"""Reward against throughput for every method on the medium-load configuration.

The claim this figure has to carry is the paper's central observation: ranking
the methods by reward and ranking them by throughput disagree at the top. In a
table that costs the reader four number comparisons across two columns; here it
is the position of one marker. IteratedGreedy sits to the right of
SetupAwareSRPT on throughput while sitting below it on reward, so the point
that finishes the most jobs is not the point that collects the most reward.

The dashed line is an ordinary least-squares fit through the setup-blind rules
and SetupAwareSRPT, i.e. the relation "more reward means more throughput" that
holds while a method is doing what the reward asks. IteratedGreedy is the
method that departs from it, and the vertical distance from the line is the
throughput its search finds and the reward does not credit.

PPO is drawn per seed rather than pooled, so the spread between seeds stays
visible next to the gap being claimed.

Renders two variants, since one \\includegraphics width cannot serve both
targets at once: the current single-column preprint (5.42in \\textwidth, 12pt
body text) and the eventual two-column journal layout (one column is about
3.3in, 10pt body text). Scaling a single image by width alone ignores that the
journal's body text is itself smaller, so a width-only rescale overscales the
figure relative to its own caption there. Each variant is rendered at its own
target width with a font size calibrated to that target's body text, not
derived from the other by a width ratio.

Reads (30 episodes per file, one row per episode), all evaluated under the
scheduling_stages=[3,4] action space the paper describes (Section 4.1/5.1):
    results/eval_s34_heuristics/medium/summary.csv    heuristics + IG
    results/eval_s34/medium_seed{0..4}/medium/summary.csv  PPO, 5 seeds

Writes:
    results/figures/reward-throughput.pdf           preprint variant (used by main.tex now)
    results/figures/reward-throughput-journal.pdf   journal variant (swap in at 5p,twocolumn)
    results/reward-throughput-preprint.png / -journal.png  for inspection
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
OUT = BASE / "figures"

# Display names and plotting groups. The group decides the colour: the fitted
# line is drawn through "blind" and "aware" only, since those are the methods
# that optimise something the reward can see.
LABELS = {
    "random": ("Random", "blind"),
    "fifo": ("FIFO", "blind"),
    "spt": ("SPT", "blind"),
    "srpt": ("SRPT", "blind"),
    "srpt_setup": ("SetupAwareSRPT", "aware"),
    "iterated_greedy": ("IteratedGreedy", "meta"),
}

COLOUR = {"blind": "#8C8C8C", "aware": "#4C72B0", "meta": "#C44E52",
          "ppo": "#55A868"}


def read_summary(path):
    with open(path) as f:
        return {r["agent"]: r for r in csv.DictReader(f)}


heuristics = read_summary(BASE / "eval_s34_heuristics" / "medium" / "summary.csv")
ppo_tables = [read_summary(BASE / "eval_s34" / f"medium_seed{i}" / "medium" / "summary.csv")
              for i in range(5)]

points = []          # (label, group, reward, jobs, reward_sd, jobs_sd)
for key, (label, group) in LABELS.items():
    row = heuristics[key]
    points.append((label, group,
                   float(row["total_reward_mean"]), float(row["n_finished_mean"]),
                   float(row["total_reward_std"]), float(row["n_finished_std"])))

ppo_seeds = []
for i, table in enumerate(ppo_tables):
    row = table["ppo"]
    ppo_seeds.append((f"PPO seed~{i}",
                      float(row["total_reward_mean"]), float(row["n_finished_mean"]),
                      float(row["total_reward_std"]), float(row["n_finished_std"])))

# --- Figure -------------------------------------------------------------

VARIANTS = {
    # name: (fig width in, fig height in, base font, out pdf stem)
    "preprint": (5.42, 3.6, 8.0, "reward-throughput"),
    "journal":  (3.3, 3.6, 6.7, "reward-throughput-journal"),
}


def render(variant_name):
    fig_w, fig_h, base_font, stem = VARIANTS[variant_name]
    label_font = base_font * (11.4 / 8.0)   # keep the same relative sizing as the base draft
    small_font = base_font * (10.0 / 8.0)

    plt.rcParams.update({"font.size": base_font, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    fit_x = [p[2] for p in points if p[1] in ("blind", "aware")]
    fit_y = [p[3] for p in points if p[1] in ("blind", "aware")]
    slope, intercept = np.polyfit(fit_x, fit_y, 1)
    xs = np.linspace(950, 2800, 100)
    ax.plot(xs, slope * xs + intercept, linestyle="--", color="0.7", linewidth=1.2,
            zorder=1, label="OLS fit, dispatching rules")

    for label, group, reward, jobs, r_sd, j_sd in points:
        ax.errorbar(reward, jobs, xerr=r_sd, yerr=j_sd, fmt="o", markersize=6,
                    color=COLOUR[group], capsize=2, elinewidth=0.8, zorder=3)

    for label, reward, jobs, r_sd, j_sd in ppo_seeds:
        ax.errorbar(reward, jobs, xerr=r_sd, yerr=j_sd, fmt="^", markersize=5.5,
                    color=COLOUR["ppo"], capsize=2, elinewidth=0.8, zorder=3)

    # Label placement differs between variants: the narrower journal panel
    # needs the legend moved to the bottom and the gap bracket moved to the
    # right margin so nothing collides at that width.
    if variant_name == "journal":
        ANNOT = {
            "Random": (0, -15), "FIFO": (0, 15), "SPT": (0, -15), "SRPT": (-10, 15),
            "SetupAwareSRPT": (0, -15), "IteratedGreedy": (0, 15),
        }
        ALIGN = {"Random": "center", "FIFO": "center", "SPT": "center",
                 "SRPT": "right", "SetupAwareSRPT": "center", "IteratedGreedy": "center"}
        VALIGN = {"Random": "top", "FIFO": "bottom", "SPT": "top",
                  "SRPT": "bottom", "SetupAwareSRPT": "top", "IteratedGreedy": "bottom"}
    else:
        ANNOT = {
            "Random": (0, -13), "FIFO": (0, 13), "SPT": (0, -13), "SRPT": (0, 13),
            "SetupAwareSRPT": (0, -13), "IteratedGreedy": (-14, 14),
        }
        ALIGN = {"Random": "center", "FIFO": "center", "SPT": "center",
                 "SRPT": "left", "SetupAwareSRPT": "center", "IteratedGreedy": "right"}
        VALIGN = {"Random": "top", "FIFO": "bottom", "SPT": "top",
                  "SRPT": "center", "SetupAwareSRPT": "top", "IteratedGreedy": "bottom"}

    for label, group, reward, jobs, _, _ in points:
        dx, dy = ANNOT[label]
        ax.annotate(label, (reward, jobs), textcoords="offset points",
                    xytext=(dx, dy), fontsize=label_font, color=COLOUR[group],
                    ha=ALIGN[label], va=VALIGN[label])

    ppo_anchor_reward = np.mean([p[1] for p in ppo_seeds])
    ppo_anchor_jobs = np.mean([p[2] for p in ppo_seeds])
    if variant_name == "journal":
        ax.annotate("PPO\n(5 seeds)", (ppo_anchor_reward, ppo_anchor_jobs),
                    textcoords="offset points", xytext=(0, -32), fontsize=label_font,
                    color=COLOUR["ppo"], ha="center", va="top")
    else:
        ax.annotate("PPO (5 seeds)", (ppo_anchor_reward, ppo_anchor_jobs),
                    textcoords="offset points", xytext=(-12, 13), fontsize=label_font,
                    color=COLOUR["ppo"], ha="right")

    # The gap the paper is about: same reward band, 23 jobs apart.
    ig = next(p for p in points if p[0] == "IteratedGreedy")
    aware = next(p for p in points if p[0] == "SetupAwareSRPT")

    if variant_name == "journal":
        x_br = 2790
        ax.annotate("", xy=(x_br, ig[3]), xytext=(x_br, aware[3]),
                    arrowprops=dict(arrowstyle="<->", color="0.45", linewidth=1))
        for y in (ig[3], aware[3]):
            ax.plot([x_br, x_br + 24], [y, y], color="0.45", linewidth=0.8,
                    linestyle=":", zorder=1)
        ax.text(x_br + 34, (ig[3] + aware[3]) / 2, "+23 jobs\nat less\nreward",
                fontsize=small_font, color="0.35", ha="left", va="center")
        ax.set_xlim(880, 3100)
        ax.set_ylim(160, 260)
        ax.legend(fontsize=small_font, frameon=False, loc="lower center",
                  bbox_to_anchor=(0.5, -0.32))
    else:
        x_br = 2865
        ax.annotate("", xy=(x_br, ig[3]), xytext=(x_br, aware[3]),
                    arrowprops=dict(arrowstyle="<->", color="0.45", linewidth=1))
        for y in (ig[3], aware[3]):
            ax.plot([x_br - 24, x_br], [y, y], color="0.45", linewidth=0.8,
                    linestyle=":", zorder=1)
        ax.text(x_br - 34, (ig[3] + aware[3]) / 2, "$+23$ jobs\nat less reward",
                fontsize=small_font, color="0.35", ha="right", va="center")
        ax.set_xlim(880, 2960)
        ax.set_ylim(168, 252)
        ax.legend(fontsize=small_font, frameon=False, loc="upper left")

    ax.set_xlabel("Episode reward")
    ax.set_ylabel("Finished jobs per episode")

    fig.tight_layout()
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"reward-throughput-{variant_name}.png", dpi=200, bbox_inches="tight")
    print("wrote", OUT / f"{stem}.pdf", "and",
          BASE / f"reward-throughput-{variant_name}.png")
    plt.close(fig)

    return slope, intercept, ig


for variant_name in VARIANTS:
    slope, intercept, ig = render(variant_name)

# --- Report the numbers so they can be checked against Table 5 --------------

print()
print(f"{'method':<18}{'reward':>10}{'jobs':>9}")
for label, _, reward, jobs, _, _ in points:
    print(f"{label:<18}{reward:>10.1f}{jobs:>9.1f}")
for label, reward, jobs, _, _ in ppo_seeds:
    print(f"{label.replace('~', ' '):<18}{reward:>10.1f}{jobs:>9.1f}")
print()
print(f"fit through dispatching rules: jobs = {slope:.4f} * reward + {intercept:.1f}")
print(f"IG residual above that fit: {ig[3] - (slope * ig[2] + intercept):+.1f} jobs")
