"""Regime figure: iterated greedy minus SetupAwareSRPT across four disturbance axes.

Replaces the 16-row table in the results section. The claim the figure has to
carry is that the margin never closes, so every panel plots the paired
difference against a zero line rather than two absolute throughput curves --
the gap is the quantity of interest, and on an absolute scale it is the small
distance between two lines that both slope downwards.

The panels are ordered by what the disturbance does, which is the paper's
actual finding: the first scatters durations and leaves the margin flat, the
other two remove capacity and lower it on average -- though neither does so
monotonically, and the memoryless failure series rises rather than falls. The fourth axis of the paper,
inspection error, is not plotted -- only one level was tested and no sweep was
run, so it stays a sentence in the text (Kendall tau = 0.85).

Error bars are bootstrap 95% CIs over the paired per-episode differences (the
two methods are evaluated on identical episode seeds, so the pairing is real).

Reads:
    results/cv_sweep_heuristics.csv
    results/ig_sweep.csv              (failure levels eta 1500/750/350)
    results/failure_stress_heuristics.csv (failure levels eta 500/250)
    results/rework_sweep.csv

Writes results/figures/regimes.pdf (used by the paper) and
results/figures/regimes.png (for inspection).
"""

import collections
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent
RNG = np.random.default_rng(0)
N_BOOT = 10000

# Agent labels differ between the sweep scripts.
IG_NAMES = {"iterated_greedy", "ig"}
SA_NAMES = {"srpt_setup", "sa"}


def paired_deltas(rows, level_key, level_value_of=None):
    """Group per-episode results into paired IG-minus-SetupAwareSRPT differences.

    Returns {level: array of per-episode deltas}, pairing on episode index.
    """
    by_level = collections.defaultdict(lambda: {"ig": {}, "sa": {}})
    for row in rows:
        level = level_value_of(row) if level_value_of else float(row[level_key])
        side = "ig" if row["agent"] in IG_NAMES else "sa" if row["agent"] in SA_NAMES else None
        if side is None:
            continue
        by_level[level][side][int(row["episode"])] = int(row["n_finished"])

    out = {}
    for level, sides in by_level.items():
        episodes = sorted(set(sides["ig"]) & set(sides["sa"]))
        if not episodes:
            continue
        out[level] = np.array([sides["ig"][e] - sides["sa"][e] for e in episodes], float)
    return out


def boot_ci(deltas):
    """Mean and bootstrap 95% CI of a set of paired differences."""
    draws = RNG.choice(deltas, size=(N_BOOT, deltas.size), replace=True).mean(axis=1)
    return deltas.mean(), np.percentile(draws, 2.5), np.percentile(draws, 97.5)


def read(name):
    with open(BASE / name) as f:
        return list(csv.DictReader(f))


# --- Load the four axes -----------------------------------------------------

cv = paired_deltas(read("cv_sweep_heuristics.csv"), "proc_time_cv")

# Failure axis: beta=3.0 levels are split across two files by eta.
ETA_FROM_CONFIG = {
    "dynamic_medium_weibull_eta1500": 1500,
    "dynamic_medium_weibull_eta750": 750,
    "dynamic_medium_weibull_eta350": 350,
}
sweep_rows = [r for r in read("ig_sweep.csv") if r["config"] in ETA_FROM_CONFIG]
fail = paired_deltas(sweep_rows, None,
                     level_value_of=lambda r: ETA_FROM_CONFIG[r["config"]])
stress = read("failure_stress_heuristics.csv")
fail.update(paired_deltas([r for r in stress if r["weibull_beta"] == "3.0"],
                          "weibull_eta"))
# beta = 1.0 (memoryless failures) is a separate series on the same axis.
fail_b1 = paired_deltas([r for r in stress if r["weibull_beta"] == "1.0"],
                        "weibull_eta")

rework = paired_deltas(read("rework_sweep.csv"), "rework_prob")

# --- Figure -----------------------------------------------------------------

# Drawn at the width it is printed at: both columns of the two-column journal
# layout (about 7.1in), since three panels need more horizontal room than a
# single column gives. Font size scales with that width so labels come out at
# body-text size after \includegraphics rescales the PDF to \textwidth.
FIG_W = 7.1

plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False})

fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 3.3), sharey=True)

SCATTER = "#4C72B0"   # disturbances that scatter durations
REMOVE = "#C44E52"    # disturbances that remove capacity


def draw(ax, series, colour, label=None, marker="o"):
    levels = sorted(series)
    stats = [boot_ci(series[lv]) for lv in levels]
    means = [s[0] for s in stats]
    lo = [s[0] - s[1] for s in stats]
    hi = [s[2] - s[0] for s in stats]
    ax.errorbar(range(len(levels)), means, yerr=[lo, hi], color=colour,
                marker=marker, markersize=3.5, capsize=2, linewidth=1.2,
                label=label)
    return levels


def finish(ax, levels, xlabel, title, tick_labels=None):
    ax.axhline(0, color="0.35", linewidth=1, linestyle="--")
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels(tick_labels if tick_labels else
                       [("%g" % lv) for lv in levels])
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=11.1)
    ax.set_ylim(-2, 34)


# (a) process-time variability
levels = draw(axes[0], cv, SCATTER)
finish(axes[0], levels, r"coefficient of variation $c_\mathrm{v}$",
       "Process-time variability")
axes[0].set_ylabel("IG $-$ SetupAwareSRPT\n(jobs per episode)")

# (b) machine failures: two shape parameters share one axis. Eta decreases
#     left to right so that harsher conditions sit to the right, as on the
#     other two panels.
order = sorted(fail, reverse=True)
stats = [boot_ci(fail[lv]) for lv in order]
axes[1].errorbar(range(len(order)), [s[0] for s in stats],
                 yerr=[[s[0] - s[1] for s in stats],
                       [s[2] - s[0] for s in stats]],
                 color=REMOVE, marker="o", markersize=3.5, capsize=2,
                 linewidth=1.2, label=r"$\beta = 3.0$ (wear-out)")

order_b1 = sorted(fail_b1, reverse=True)
stats_b1 = [boot_ci(fail_b1[lv]) for lv in order_b1]
axes[1].errorbar([order.index(lv) for lv in order_b1],
                 [s[0] for s in stats_b1],
                 yerr=[[s[0] - s[1] for s in stats_b1],
                       [s[2] - s[0] for s in stats_b1]],
                 color=REMOVE, marker="s", markersize=3.5, capsize=2,
                 linewidth=1.2, linestyle=":",
                 label=r"$\beta = 1.0$ (memoryless)")

finish(axes[1], order, r"characteristic life $\eta_F$ (min)",
       "Machine failures", tick_labels=[("%g" % lv) for lv in order])
axes[1].legend(fontsize=8.5, frameon=False, loc="lower left")

# (c) rework probability
levels = draw(axes[2], rework, REMOVE)
finish(axes[2], levels, "rework probability", "Rework")

for ax, tag in zip(axes, "abc"):
    ax.text(-0.02, 1.12, f"({tag})", transform=ax.transAxes,
            fontweight="bold", fontsize=11.1)

# The reading of the figure is carried by the caption in the paper; repeating
# it inside the figure costs width the three panels need at print size.

fig.tight_layout()
# The PDF is the figure the paper includes; the PNG is for quick inspection.
OUT = BASE / "figures"
fig.savefig(OUT / "regimes.pdf", bbox_inches="tight")
fig.savefig(OUT / "regimes.png", dpi=200, bbox_inches="tight")

# --- Report the numbers so they can be checked against the table ------------

print(f"{'axis':<22}{'level':>10}{'delta':>9}{'95% CI':>18}")
for name, series in (("process-time cv", cv), ("failures beta=3.0", fail),
                     ("failures beta=1.0", fail_b1), ("rework", rework)):
    for lv in sorted(series):
        m, lo, hi = boot_ci(series[lv])
        print(f"{name:<22}{lv:>10g}{m:>9.1f}{f'[{lo:.1f}, {hi:.1f}]':>18}")
print()
print("wrote", OUT / "regimes.pdf", "and", OUT / "regimes.png")
