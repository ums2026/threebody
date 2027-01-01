"""Compare TRIAD with physics alone, MACE and SHIFT on kinds they never trained on."""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COUNTS = [0, 2, 4, 8, 16]
REPEATS = 11
KINDS = [f"{number:02d}" for number in range(2, 24)]
TRIAD = Path("results/triad")
SHIFT = Path("results/shift/extra_lr0.001")
PICKS = np.random.default_rng(0).integers(0, len(KINDS), (10_000, len(KINDS)))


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


def resampled(squares):
    return np.sqrt(squares.mean(axis=1)[PICKS].mean(axis=1))


def compare(name, ours, theirs):
    low, high = np.percentile(resampled(ours) - resampled(theirs), [2.5, 97.5])
    better = int((ours.mean(axis=1) < theirs.mean(axis=1)).sum())
    verdict = "better" if high < 0 else "worse" if low > 0 else "not clear"
    print(f"{name:38} {rmse(ours) - rmse(theirs):+.3f}   {low:+.3f} to {high:+.3f}   {better:2d} of 22 kinds improved   {verdict}")


curves = {
    "SHIFT": {count: squared_errors(SHIFT, count, "corrected") for count in COUNTS},
    "TRIAD without gate": {count: squared_errors(TRIAD, count, "no_gate") for count in COUNTS},
    "TRIAD": {count: squared_errors(TRIAD, count, "triad") for count in COUNTS},
}
field, mace = squared_errors(TRIAD, 16, "field"), squared_errors(TRIAD, 16, "mace")
if not np.allclose(mace, squared_errors(SHIFT, 16, "mace")):
    raise SystemExit("TRIAD and SHIFT were not tested on the same trimers")

print(f"RMSE on unseen kinds (kcal/mol).  MACE {rmse(mace):.3f}   physics alone {rmse(field):.3f}\n")
print("kinds " + "".join(f"{name:>20}" for name in curves))
for count in COUNTS:
    print(f"{count:5d} " + "".join(f"{rmse(curves[name][count]):>20.3f}" for name in curves))

print("\nMain test, 16 kinds:")
compare("TRIAD minus physics alone", curves["TRIAD"][16], field)
print("\nOther comparisons, 16 kinds:")
compare("TRIAD minus MACE", curves["TRIAD"][16], mace)
compare("TRIAD minus SHIFT", curves["TRIAD"][16], curves["SHIFT"][16])
compare("TRIAD minus TRIAD without gate", curves["TRIAD"][16], curves["TRIAD without gate"][16])
compare("TRIAD without gate minus physics", curves["TRIAD without gate"][16], field)

print("\nGate chosen in the 11 repeats (0 = physics only, infinite = no gate), and water validation RMSE:")
for count in COUNTS:
    runs = [json.loads((TRIAD / f"repeat{r}_kinds{count:02d}" / "settings.json").read_text()) for r in range(REPEATS)]
    chosen = Counter(str(run["gate_times_typical"]) for run in runs)
    print(f"{count:5d} kinds   gate {dict(sorted(chosen.items()))}   water: physics "
          f"{np.mean([run['water_validation_field'] for run in runs]):.3f}, corrected "
          f"{np.mean([run['water_validation_corrected'] for run in runs]):.3f}")

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(6.5, 4.6), layout="constrained")
styles = {"SHIFT": ("#8A8A8A", "s", "--"), "TRIAD without gate": ("#C77700", "^", ":"), "TRIAD": ("#0B5CAD", "o", "-")}
for place, (name, (color, marker, dashes)) in enumerate(styles.items()):
    heights = np.array([rmse(curves[name][count]) for count in COUNTS])
    ranges = np.array([np.percentile(resampled(curves[name][count]), [2.5, 97.5]) for count in COUNTS]).T
    ax.errorbar(np.arange(len(COUNTS)) + 0.09 * (place - 1), heights,
                yerr=np.abs(ranges - heights), color=color, marker=marker, linestyle=dashes,
                capsize=2, elinewidth=0.9, linewidth=2.2 if name == "TRIAD" else 1.4, label=name)
for squares, name, dashes in [(mace, "MACE", "-"), (field, "Physics alone", "--")]:
    ax.axhline(rmse(squares), color="black", linewidth=1, linestyle=dashes, label=name, zorder=0)
ax.set_xticks(range(len(COUNTS)), COUNTS)
ax.set_ylim(bottom=0)
ax.set_xlabel("New kinds of molecules in training")
ax.set_ylabel("RMSE on unseen kinds (kcal/mol)")
ax.set_title("Three-body error on molecules never seen in training\n(bars: 95% range, resampling the 22 kinds)", fontsize=11, loc="left")
fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=10)
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/triad_graph.png", dpi=200)
print("\nsaved figures/triad_graph.png")
