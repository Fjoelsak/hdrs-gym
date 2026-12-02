"""Type-batching mechanism figure (Run 38a, Weibull high failures).

Two panels covering the causal claim of the paper:

  (a) Paired episodes: changeovers vs jobs finished, PPO against
      SetupAwareSRPT on identical episode seeds. Shows that PPO sits to the
      left (fewer changeovers) and above (more jobs finished).
  (b) Per training seed: changeovers avoided against the throughput gain.
      The five seeds fall on a line (r = 0.994), and the seed that fails to
      reduce changeovers is the seed that loses on throughput.

Reads results/episode_strategy/run38a_seed*/episode_strategy.csv.
"""

import csv
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
BASE = HERE / "episode_strategy"
OUT = HERE / "figures" / "run38a_mechanism.png"
OUT_PDF = HERE / "figures" / "run38a-mechanism.pdf"
SEEDS = range(5)
SETUP_SAVING_MIN = 23.0  # 25 min cross-type minus 2 min same-type

PPO_COLOR = "royalblue"
HEUR_COLOR = "darkgreen"


def load_seed(seed):
    """Return (ppo_rows, srpt_rows) ordered by episode for one training seed."""
    path = BASE / f"run38a_seed{seed}" / "episode_strategy.csv"
    by_agent = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            by_agent.setdefault(row["agent"], []).append(row)
    key = lambda r: int(r["episode"])
    return sorted(by_agent["ppo"], key=key), sorted(by_agent["srpt_setup"], key=key)


# Drawn at the width it is printed at: both columns of the two-column journal
# layout (about 7.1in), since two panels need more horizontal room than a
# single column gives. Font size scales with that width so labels come out at
# body-text size after \includegraphics rescales the PDF to \textwidth.
plt.rcParams.update({"font.size": 10.5})
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.1, 3.15))

# --- Panel (a): per-episode differences ------------------------------------
# SetupAwareSRPT is deterministic and sees the same 30 episode seeds for every
# training seed, so plotting both agents as raw points would show 150 PPO
# points against 30 heuristic ones. Plotting the paired *difference* per
# episode keeps every comparison visible and puts the claim on the axes: left
# of zero means fewer changeovers, above zero means more jobs finished.
d_setups, d_finished = [], []
for seed in SEEDS:
    ppo, heur = load_seed(seed)
    for p, h in zip(ppo, heur):
        d_setups.append(float(p["total_setups"]) - float(h["total_setups"]))
        d_finished.append(float(p["n_finished"]) - float(h["n_finished"]))

ax_a.axhline(0, color="black", lw=0.8, alpha=0.5)
ax_a.axvline(0, color="black", lw=0.8, alpha=0.5)
ax_a.scatter(d_setups, d_finished, s=9, color=PPO_COLOR, alpha=0.5,
             edgecolor="none", zorder=2)
ax_a.scatter([st.mean(d_setups)], [st.mean(d_finished)], s=90, marker="X",
             color="crimson", edgecolor="white", linewidth=1.5, zorder=4,
             label=f"mean ({st.mean(d_setups):+.1f}, {st.mean(d_finished):+.1f})")

favourable = sum(1 for x, y in zip(d_setups, d_finished) if x < 0 and y > 0)
ax_a.text(0.03, 0.03,
          f"fewer changeovers and more jobs:\n{favourable}/{len(d_setups)} episodes",
          transform=ax_a.transAxes, fontsize=8.5, va="bottom",
          bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.85,
                    edgecolor="lightgray"))

ax_a.set_xlabel("$\Delta$ changeovers (PPO $-$ rule)", fontsize=10.5)
ax_a.set_ylabel("$\Delta$ jobs finished", fontsize=10.5)
ax_a.set_title("(a) Paired episodes",
               fontsize=11.1, fontweight="bold")
ax_a.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
ax_a.grid(alpha=0.3)

# --- Panel (b): per-seed relationship --------------------------------------
saved, gain = [], []
for seed in SEEDS:
    ppo, heur = load_seed(seed)
    saved.append(st.mean(float(h["total_setups"]) - float(p["total_setups"])
                         for p, h in zip(ppo, heur)))
    gain.append(st.mean(float(p["n_finished"]) - float(h["n_finished"])
                        for p, h in zip(ppo, heur)))

r, p_val = stats.pearsonr(saved, gain)
fit = np.poly1d(np.polyfit(saved, gain, 1))
xs = np.linspace(min(saved) - 2, max(saved) + 2, 100)
ax_b.plot(xs, fit(xs), color="gray", ls="--", lw=1.2,
          label=f"$r = {r:.3f}$ ($p = {p_val:.3f}$)")

ax_b.axhline(0, color="black", lw=0.8, alpha=0.5)
ax_b.axvline(0, color="black", lw=0.8, alpha=0.5)
ax_b.scatter(saved, gain, s=55, color=PPO_COLOR, edgecolor="white",
             linewidth=1.5, zorder=3)
# Seeds 0 and 2 sit close together, so their labels go on opposite sides.
LABEL_OFFSET = {0: (-7, -3), 2: (7, -3)}
for seed, (x, y) in enumerate(zip(saved, gain)):
    dx, dy = LABEL_OFFSET.get(seed, (7, -3))
    ax_b.annotate(f"seed {seed}", (x, y), textcoords="offset points",
                  xytext=(dx, dy), fontsize=8.5,
                  ha="right" if dx < 0 else "left")

ax_b.set_xlabel("Changeovers avoided", fontsize=10.5)
ax_b.set_ylabel("Additional jobs finished", fontsize=10.5)
ax_b.set_title("(b) Per training seed",
               fontsize=11.1, fontweight="bold")
ax_b.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
ax_b.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_PDF, bbox_inches="tight")
plt.savefig(OUT, dpi=200, bbox_inches="tight")
print(f"Saved to {OUT_PDF} and {OUT}")
print(f"  mean changeovers avoided: {st.mean(saved):.1f} "
      f"({st.mean(saved) * SETUP_SAVING_MIN:.0f} machine-minutes)")
print(f"  correlation r={r:.3f}, p={p_val:.3f}")
