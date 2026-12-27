import csv
from pathlib import Path

import numpy as np

OUT = Path("data/splits/3b69_curve.csv")
KINDS = [f"{number:02d}" for number in range(2, 24)]  # 01 is water
REPEATS = 11
TEST_KINDS = 6

if OUT.exists():
    raise SystemExit(f"{OUT} already exists. Nothing was changed.")

rng = np.random.default_rng(0)

# 3 shuffles x 22 kinds = 66 = 11 repeats x 6 test kinds,
# so every kind is tested exactly 3 times.
while True:
    order = np.concatenate([rng.permutation(KINDS) for _ in range(3)])
    tests = order.reshape(REPEATS, TEST_KINDS).tolist()
    if all(len(set(test)) == TEST_KINDS for test in tests):
        break

with open(OUT, "w", newline="") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["repeat", "role", "order", "crystal"])
    for repeat, test in enumerate(tests):
        pool = rng.permutation([kind for kind in KINDS if kind not in test]).tolist()
        for role, kinds in [("test", test), ("train", pool)]:
            for place, kind in enumerate(kinds):
                writer.writerow([repeat, role, place, kind])
