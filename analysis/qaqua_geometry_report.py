"""Report on q-AQUA geometries. Reads only: removes nothing, splits nothing.

1. Trimers where find_molecules does not give three H2O.
2. Trimers with an O-H bond outside three windows.
3. Largest O-O distance per trimer -> figures/qaqua_max_oo.png

Run from the project folder:  .venv/bin/python -m analysis.qaqua_geometry_report

ASSUMPTION for 2: H1,H2 belong to O1, H3,H4 to O2, H5,H6 to O3. The source
README does not state this. Counts using each H's nearest O are printed too.
"""

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms

from src.decompose import find_molecules
from src.qaqua import load_qaqua

OUT = Path(__file__).resolve().parents[1] / "figures" / "qaqua_max_oo.png"
WINDOWS = ((0.8, 1.2), (0.75, 1.25), (0.7, 1.3))  # angstrom
PERCENTILES = (80, 90, 95)
BIN_WIDTH = 0.25  # angstrom
OWN_O = np.array([0, 0, 1, 1, 2, 2])
INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e7e7e7", "#257de0"

data = load_qaqua()
n = len(data.positions)
print(f"{n} trimers")

# 1. find_molecules
symbols = list(data.elements)
expected = [[0, 1, 6], [2, 3, 7], [4, 5, 8]]
failures, regrouped = {}, []
for i, xyz in enumerate(data.positions):
    molecules = find_molecules(Atoms(symbols, positions=xyz))
    formulas = sorted("".join(sorted(symbols[a] for a in m)) for m in molecules)
    if formulas != ["HHO"] * 3:
        failures[i] = " + ".join(formulas)
    elif sorted(molecules) != expected:
        regrouped.append(i)
print(f"\n1. Not three H2O: {len(failures)} ({100 * len(failures) / n:.2f}%)")
for pieces, count in Counter(failures.values()).most_common():
    print(f"   {count:5d}  {pieces}")
print(f"   three H2O, but grouped differently from the file order: {len(regrouped)}")

# 2. O-H bonds
h, o = data.positions[:, :6], data.positions[:, 6:]
oh = np.linalg.norm(h[:, :, None] - o[:, None], axis=-1)  # (n, 6 H, 3 O)
own, nearest = oh[:, range(6), OWN_O], oh.min(axis=2)
failed = np.zeros(n, dtype=bool)
failed[list(failures)] = True
print("\n2. Trimers with any O-H bond outside the window")
for lo, hi in WINDOWS:
    short, long = (own < lo).any(1), (own > hi).any(1)
    out = short | long
    near = ((nearest < lo) | (nearest > hi)).any(1)
    print(f"   {lo}-{hi}: {out.sum()} ({100 * out.mean():.2f}%)  short {short.sum()}, "
          f"long {long.sum()}, both {(short & long).sum()}; nearest-O version {near.sum()}; "
          f"find_molecules failures inside the window {(failed & ~out).sum()}")

# 3. largest O-O distance
max_oo = np.max([np.linalg.norm(o[:, a] - o[:, b], axis=1)
                 for a, b in ((0, 1), (0, 2), (1, 2))], axis=0)
marks = np.percentile(max_oo, PERCENTILES)
print(f"\n3. Largest O-O distance (A): min {max_oo.min():.3f}, "
      f"median {np.median(max_oo):.3f}, max {max_oo.max():.3f}")
for q, value in zip(PERCENTILES, marks):
    print(f"   {q}th percentile {value:.3f}")

edges = np.arange(np.floor(max_oo.min() / BIN_WIDTH),
                  np.ceil(max_oo.max() / BIN_WIDTH) + 1) * BIN_WIDTH
counts, _ = np.histogram(max_oo, edges)
assert counts.sum() == n
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(edges[:-1], counts, width=BIN_WIDTH, align="edge",
       color=BLUE, edgecolor="white", linewidth=0.6)
top = counts.max()
for q, value, height in zip(PERCENTILES, marks, (1.0, 0.88, 0.76)):
    ax.plot([value, value], [0, top * height], color=INK, linewidth=1)
    ax.text(value + 0.08, top * height, f"{q}th: {value:.2f} Å",
            va="top", color=INK, fontsize=9)
ax.set_xlabel("Largest O–O distance in the trimer (Å)", color=MUTED)
ax.set_ylabel("Trimers per bin", color=MUTED)
ax.yaxis.set_major_formatter("{x:,.0f}")
ax.set_axisbelow(True)
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color("#c2c2c2")
ax.tick_params(colors=MUTED, length=0)
fig.suptitle(f"q-AQUA largest O–O distance, {n:,} water trimers",
             x=0.02, ha="left", color=INK, fontsize=13)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print(f"wrote {OUT}")
