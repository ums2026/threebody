"""Compare FIELD with MACE on the 22 non-water kinds of 3B-69."""
import csv
from pathlib import Path

import numpy as np

from src.training_data_3b69 import load_3b69

KINDS = [f"{number:02d}" for number in range(2, 24)]  # 01 is water
OUT = Path("results/field/scores.csv")

with open("results/field/predictions.csv") as file:
    rows = {row["trimer_id"]: row for row in csv.DictReader(file)}
data = load_3b69()
ids, crystal = [str(name) for name in data.trimer_id], np.asarray(data.crystal).astype(str)
if len(ids) != 69 or set(ids) != set(rows):
    raise SystemExit("The predictions and the reference energies are not for the same 69 trimers")
reference = np.asarray(data.reference, dtype=float)
models = {"zero": np.zeros(69), "MACE medium": np.asarray(data.mace, dtype=float)}
for name in ["polarization", "field", "field_exchange"]:
    if name not in rows[ids[0]]:
        continue
    models[name] = np.array([float(rows[i][name]) for i in ids])


def by_kind(prediction):
    """Squared errors: one row per kind, three trimers each."""
    squares = (prediction - reference) ** 2
    table = [squares[crystal == kind] for kind in KINDS]
    if any(len(row) != 3 for row in table):
        raise SystemExit("Every kind must have exactly 3 trimers")
    return np.array(table)


picks = np.random.default_rng(0).integers(0, len(KINDS), (10_000, len(KINDS)))


def resampled(squares):
    return np.sqrt(squares.mean(axis=1)[picks].mean(axis=1))


squares = {name: by_kind(prediction) for name, prediction in models.items()}
lines = [["model", "rmse", "low", "high", "minus_mace", "diff_low", "diff_high", "average_error", "kinds_better_than_mace"]]
not_water = np.isin(crystal, KINDS)
for name, table in squares.items():
    low, high = np.percentile(resampled(table), [2.5, 97.5])
    apart = np.percentile(resampled(table) - resampled(squares["MACE medium"]), [2.5, 97.5])
    better = int((table.mean(axis=1) < squares["MACE medium"].mean(axis=1)).sum())
    lines.append([name, np.sqrt(table.mean()), low, high,
                  np.sqrt(table.mean()) - np.sqrt(squares["MACE medium"].mean()), *apart,
                  (models[name] - reference)[not_water].mean(), better])
for line in lines:
    print("  ".join(f"{x:>14.3f}" if isinstance(x, float) else f"{x!s:>14}" for x in line))

print("\nEach kind (RMSE):")
print("  ".join(f"{x:>14}" for x in ["kind", *squares]))
for row, kind in enumerate(KINDS):
    print("  ".join([f"{kind:>14}", *(f"{np.sqrt(table[row].mean()):>14.3f}" for table in squares.values())]))
water = crystal == "01"
print("\nWater (3 trimers, not in the score):",
      ", ".join(f"{name} {np.sqrt(((p - reference)[water] ** 2).mean()):.3f}" for name, p in models.items()))

with open(OUT, "w", newline="") as file:
    csv.writer(file, lineterminator="\n").writerows(lines)
