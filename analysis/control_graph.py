"""Compare the small first network with the first network, SHIFT and MACE on unseen kinds.

A copy of analysis/shift_graph.py with the control from DECISIONS.md added: the first
network with hidden size 22, about as many weights as SHIFT.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COUNTS = [0, 2, 4, 8, 16]
REPEATS = 11
KINDS = [f"{number:02d}" for number in range(2, 24)]
SMALL_RATE = None  # set to the learning rate the rule in DECISIONS.md picks
if SMALL_RATE is None:
    raise SystemExit("Set SMALL_RATE first, from water validation only")
FOLDERS = {
    "first network": Path("results/curve"),
    "small first network": Path(f"results/curve_h22_lr{SMALL_RATE}"),
    "SHIFT": Path("results/shift/extra_lr0.001"),
    "SHIFT without extra": Path("results/shift/product_lr0.0003"),
}
POLAR = 0.161  # MACE-POLAR-1 medium, reports of December 28
PHYSICS = 0.099  # AIFF, from Table S5 of the 3B-69 paper
# PHYSICS covers the 66 non-water trimers, not all 69. Calculated from the AIFF values and the
# CCSD(T) reference in the 3B-69 supporting information, in analysis/version2_evidence.ipynb
# (cell 7, counting from 0; the row "AIFF").


def squared_errors(folder, count, column):
    """Squared test errors, one row per kind: 3 trimers x 3 repeats = 9 each."""
    errors = {kind: [] for kind in KINDS}
    for repeat in range(REPEATS):
        with open(folder / f"repeat{repeat}_kinds{count:02d}" / "predictions.csv") as file:
            for row in csv.DictReader(file):
                if row["role"] == "test":
                    errors[row["crystal"]].append((float(row[column]) - float(row["reference"])) ** 2)
    if any(len(values) != 9 for values in errors.values()):
        raise SystemExit(f"{folder}, {count} kinds: every kind must have exactly 9 test errors")
    return np.array([errors[kind] for kind in KINDS])


def rmse(squares):
    return np.sqrt(squares.mean())


def compare(ours, theirs):
    """Difference in RMSE, its 95% range from resampling whole kinds, and kinds improved."""
    picks = np.random.default_rng(0).integers(0, len(KINDS), (10_000, len(KINDS)))
    a, b = ours.mean(axis=1), theirs.mean(axis=1)
    differences = np.sqrt(a[picks].mean(axis=1)) - np.sqrt(b[picks].mean(axis=1))
    low, high = np.percentile(differences, [2.5, 97.5])
    return rmse(ours) - rmse(theirs), low, high, int((a < b).sum())


def training_error(folder, count):
    """Average final error on the new kinds the network trained on."""
    last = []
    for repeat in range(REPEATS):
        with open(folder / f"repeat{repeat}_kinds{count:02d}" / "log.csv") as file:
            last.append(float(list(csv.DictReader(file))[-1]["new_training_rmse"]))
    return np.mean(last)


errors = {name: {count: squared_errors(folder, count, "corrected") for count in COUNTS} for name, folder in FOLDERS.items()}
mace = squared_errors(FOLDERS["SHIFT"], 0, "mace")
if not np.allclose(mace, squared_errors(FOLDERS["first network"], 0, "mace")):
    raise SystemExit("The two networks were not tested on the same trimers")
print(f"MACE-OFF23 medium {rmse(mace):.3f}   MACE-POLAR-1 {POLAR}   physics (AIFF) {PHYSICS}\n")

print("RMSE on unseen kinds, with training error on seen kinds in brackets")
print("kinds " + "".join(f"{name:>22}" for name in FOLDERS))
for count in COUNTS:
    cells = []
    for name, folder in FOLDERS.items():
        seen = f"({training_error(folder, count):.3f})" if count else "(none)"
        cells.append(f"{rmse(errors[name][count]):.3f} {seen}")
    print(f"{count:5d} " + "".join(f"{cell:>22}" for cell in cells))

COMPARISONS = [
    ("small first network", "MACE"),
    ("small first network", "first network"),
    ("SHIFT", "small first network"),
    ("SHIFT", "MACE"),
    ("SHIFT", "first network"),
    ("SHIFT without extra", "MACE"),
    ("SHIFT without extra", "first network"),
]
for ours, theirs in COMPARISONS:
    print(f"\nRMSE of {ours} minus {theirs}")
    for count in COUNTS:
        other = mace if theirs == "MACE" else errors[theirs][count]
        difference, low, high, better = compare(errors[ours][count], other)
        verdict = "better" if high < 0 else "worse" if low > 0 else "not clear"
        print(f"{count:2d} kinds   {difference:+.3f}   {low:+.3f} to {high:+.3f}   {better:2d} of 22 kinds improved   {verdict}")

fig, ax = plt.subplots(figsize=(7, 4.5))
for name, color, marker in [("first network", "tab:blue", "o"), ("small first network", "tab:green", "D"), ("SHIFT", "tab:red", "s"), ("SHIFT without extra", "tab:orange", "^")]:
    ax.plot(COUNTS, [rmse(errors[name][count]) for count in COUNTS], color=color, marker=marker, label=name)
for value, name, style in [(rmse(mace), "MACE-OFF23 medium", "-"), (POLAR, "MACE-POLAR-1 medium", "--"), (PHYSICS, "physics (AIFF)", ":")]:
    ax.axhline(value, color="0.35", linestyle=style, label=name)
ax.set_xticks(COUNTS)
ax.set_ylim(bottom=0)
ax.set_xlabel("New kinds of molecules in training")
ax.set_ylabel("RMSE on kinds never seen (kcal/mol)")
ax.legend(frameon=False, fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig("figures/control_graph.png", dpi=200)
print("\nsaved figures/control_graph.png")
