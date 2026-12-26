"""Histogram of the q-AQUA three-body energies -> figures/qaqua_energies.png

Run from the project folder:  .venv/bin/python -m analysis.plot_qaqua_energies
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.qaqua import load_qaqua

OUT = Path(__file__).resolve().parents[1] / "figures" / "qaqua_energies.png"
BIN_WIDTH = 0.25  # kcal/mol
INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e7e7e7", "#257de0"

energies = load_qaqua().energies
# Bin edges are multiples of BIN_WIDTH, so zero is always an edge.
lo = np.floor(energies.min() / BIN_WIDTH)
hi = np.ceil(energies.max() / BIN_WIDTH)
edges = np.arange(lo, hi + 1) * BIN_WIDTH
counts, _ = np.histogram(energies, edges)
assert counts.sum() == len(energies)

print(f"{len(energies)} trimers, energies in kcal/mol")
print(f"min {energies.min():.3f}  max {energies.max():.3f}")
print(f"mean {energies.mean():.3f}  std {energies.std():.3f}")
for q in (1, 5, 25, 50, 75, 95, 99):
    print(f"  {q:2d}th percentile {np.percentile(energies, q):7.3f}")

fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
for ax, scale in zip(axes, ("linear", "log")):
    ax.bar(edges[:-1], counts, width=BIN_WIDTH, align="edge",
           color=BLUE, edgecolor="white", linewidth=0.6)
    ax.set_yscale(scale)
    ax.set_ylabel("Trimers per bin", color=MUTED)
    ax.set_title(f"{scale.capitalize()} count axis", loc="left", fontsize=10, color=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, length=0, which="both")
axes[0].yaxis.set_major_formatter("{x:,.0f}")
axes[1].set_ylim(bottom=0.7)
axes[1].set_xlabel("Three-body energy (kcal/mol)", color=MUTED)
fig.suptitle(f"q-AQUA three-body energies, {len(energies):,} water trimers",
             x=0.02, ha="left", color=INK, fontsize=13)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print(f"wrote {OUT}")
