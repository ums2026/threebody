"""Choose the water trimers TRIAD trains on: 5,000 for training and 1,000 for validation.

Random but repeatable. Every task holds the same mix, so any finished tasks can be used.
"""
import csv
from pathlib import Path

import numpy as np

from src.training_data import load_set

OUT = Path("data/splits/triad_water.csv")
TASKS = 60
COUNTS = {"train": 5000, "validation": 1000}

if OUT.exists():
    raise SystemExit(f"{OUT} already exists. Nothing was changed.")
rng = np.random.default_rng(0)
rows = []
for name, count in COUNTS.items():
    index = np.asarray(load_set(name).trimer_index)
    chosen = rng.permutation(len(index))[:count]
    rows += [[place % TASKS, name, int(index[row])] for place, row in enumerate(chosen)]
rows.sort()
with open(OUT, "w", newline="") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["task", "set", "trimer_index"])
    writer.writerows(rows)
print(f"saved {len(rows)} water trimers in {TASKS} tasks")
