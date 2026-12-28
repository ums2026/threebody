import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COUNTS = [0, 2, 4, 8, 16]
REPEATS = 11
KINDS = [f"{number:02d}" for number in range(2, 24)]


def squared_errors(count):
    """Squared test errors by kind: 3 trimers x 3 repeats = 9 per kind."""
    mace = {kind: [] for kind in KINDS}
    network = {kind: [] for kind in KINDS}
    zero = {kind: [] for kind in KINDS}
    for repeat in range(REPEATS):
        path = Path(f"results/curve/repeat{repeat}_kinds{count:02d}/predictions.csv")
        with open(path) as file:
            for row in csv.DictReader(file):
                if row["role"] == "test":
                    reference = float(row["reference"])
                    mace[row["crystal"]].append((float(row["mace"]) - reference) ** 2)
                    network[row["crystal"]].append((float(row["corrected"]) - reference) ** 2)
                    zero[row["crystal"]].append(reference ** 2)
    table = [np.array([errors[kind] for kind in KINDS]) for errors in (mace, network, zero)]
    assert all(part.shape == (22, 9) for part in table), "every kind needs 9 test errors"
    return [part.mean(axis=1) for part in table]


rng = np.random.default_rng(0)
samples = rng.integers(0, 22, size=(10000, 22))  # resample whole kinds

print("kinds   MACE    network   difference   95% range of difference   kinds improved")
line, low, high = [], [], []
for count in COUNTS:
    mace, network, zero = squared_errors(count)
    mace_rmse, network_rmse = np.sqrt(mace.mean()), np.sqrt(network.mean())
    many = np.sqrt(network[samples].mean(axis=1))
    difference = many - np.sqrt(mace[samples].mean(axis=1))
    a, b = np.percentile(difference, [2.5, 97.5])
    print(f"{count:5d}   {mace_rmse:.3f}   {network_rmse:.3f}     {network_rmse - mace_rmse:+.3f}"
          f"       {a:+.3f} to {b:+.3f}          {(network < mace).sum()} of 22")
    line.append(network_rmse)
    low.append(network_rmse - np.percentile(many, 2.5))
    high.append(np.percentile(many, 97.5) - network_rmse)

print(f"always guessing zero: {np.sqrt(zero.mean()):.3f}")

figure, axis = plt.subplots(figsize=(7, 4.5))
axis.axhline(mace_rmse, color="#555555", linestyle="--", label="MACE alone")
axis.errorbar(COUNTS, line, yerr=[low, high], color="#1f6fd1", marker="o", capsize=3, label="MACE + network")
axis.set_xticks(COUNTS)
axis.set_ylim(bottom=0)
axis.set_xlabel("New kinds of molecules in training (water always included)")
axis.set_ylabel("Error on unseen molecules (RMSE, kcal/mol)")
axis.set_title("Error on molecules the network never saw")
axis.spines[["top", "right"]].set_visible(False)
axis.legend(frameon=False)
figure.tight_layout()
figure.savefig("figures/main_graph.png", dpi=200)
print("saved figures/main_graph.png")
