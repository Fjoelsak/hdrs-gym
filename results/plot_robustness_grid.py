"""Iterated greedy's advantage over PPO across the setup-intensity sweep.

Replaces the three-row grid table in the results section. The table states six
percentages and needs a footnote for the case study's own cell; the claim it
has to carry is a trend, namely that the metaheuristic's advantage grows with
changeover cost, and a trend is what a table transports worst.

Two panels, because the percentage alone hides half the story:

  (a) the gap in per cent, which is the quantity the text quotes, against
      setup intensity, with one line per load level. This is the trend: from
      about 2% where changeovers are cheap to 7-9% where they are expensive.
  (b) the absolute throughput both methods reach, which shows the trend is
      not an artefact of the denominator shrinking. Raising setup cost pulls
      both methods down, and it pulls PPO down further.

The medium-setup medium-load cell is the case study's own configuration
rather than a sweep cell, so it is drawn hollow.

Reads results/robustness_grid.csv.
Writes results/figures/robustness-grid.pdf and results/robustness-grid.png.
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
OUT_PDF = BASE / "figures" / "robustness-grid.pdf"
OUT_PNG = BASE / "figures" / "robustness-grid.png"

LOAD_STYLE = {
    "medium": dict(colour="#4C72B0", marker="o", label="medium load"),
    "high":   dict(colour="#C44E52", marker="s", label=r"high load"),
}

rows = list(csv.DictReader(open(BASE / "robustness_grid.csv")))
for r in rows:
    r["setup"] = float(r["setup_intensity_min"])
    r["ig"] = float(r["ig_n_finished"])
    r["ppo"] = float(r["ppo_n_finished"])
    r["gap_pct"] = 100.0 * (r["ig"] - r["ppo"]) / r["ig"]

# Drawn at the width it is printed at: both columns of the two-column journal
# layout (about 7.1in), since two panels need more horizontal room than a
# single column gives. Font size scales with that width so labels come out
# at body-text size after \includegraphics rescales the PDF to \textwidth.
plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False})
fig, (ax_gap, ax_abs) = plt.subplots(1, 2, figsize=(7.1, 3.0))

for load, style in LOAD_STYLE.items():
    cells = sorted((r for r in rows if r["load"] == load), key=lambda r: r["setup"])
    xs = [r["setup"] for r in cells]

    ax_gap.plot(xs, [r["gap_pct"] for r in cells], color=style["colour"],
                marker=style["marker"], markersize=4, linewidth=1.2,
                label=style["label"], zorder=2)
    # The case study's own cell is not a sweep cell: draw it hollow.
    for r in cells:
        if r["source"] == "case_study":
            ax_gap.plot([r["setup"]], [r["gap_pct"]], marker=style["marker"],
                        markersize=4, color="white", markeredgecolor=style["colour"],
                        markeredgewidth=1.2, zorder=3)

    ax_abs.plot(xs, [r["ig"] for r in cells], color=style["colour"],
                marker=style["marker"], markersize=4, linewidth=1.2, zorder=2)
    ax_abs.plot(xs, [r["ppo"] for r in cells], color=style["colour"],
                marker=style["marker"], markersize=4, linewidth=1.2,
                linestyle=":", alpha=0.75, zorder=2)

SETUP_TICKS = [12.5, 25, 37.5, 50, 62.5]

ax_gap.axhline(0, color="0.4", linewidth=0.8, linestyle="--")
ax_gap.set_xlabel("Cross-type changeover at S3/S4 (min)")
ax_gap.set_ylabel("IG advantage over PPO (%)")
ax_gap.set_title("(a) Gap", fontsize=11.1)
ax_gap.set_xticks(SETUP_TICKS)
ax_gap.set_xticklabels([str(t) for t in SETUP_TICKS])
ax_gap.set_ylim(0, 12)
ax_gap.legend(fontsize=8.5, frameon=False, loc="upper right")

ax_abs.set_xlabel("Cross-type changeover at S3/S4 (min)")
ax_abs.set_ylabel("Finished jobs per episode")
ax_abs.set_title("(b) Absolute throughput", fontsize=11.1)
ax_abs.set_xticks(SETUP_TICKS)
ax_abs.set_xticklabels([str(t) for t in SETUP_TICKS])
ax_abs.text(0.97, 0.94, "solid: IG\ndotted: PPO", transform=ax_abs.transAxes,
            fontsize=8.5, ha="right", va="top", color="0.35")

fig.tight_layout()
fig.savefig(OUT_PDF, bbox_inches="tight")
fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight")

# --- Report the numbers so they can be checked against the text -------------

print(f"{'setup':>7}{'load':>8}{'IG':>8}{'PPO':>8}{'gap %':>8}")
for r in sorted(rows, key=lambda r: (r["load"], r["setup"])):
    print(f"{r['setup']:>7g}{r['load']:>8}{r['ig']:>8.1f}{r['ppo']:>8.1f}"
          f"{r['gap_pct']:>8.1f}")
print()
print("wrote", OUT_PDF, "and", OUT_PNG)
