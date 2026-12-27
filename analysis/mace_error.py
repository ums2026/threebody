"""Three-body energy errors of medium MACE-OFF23 on q-AQUA, in kcal/mol.

Prints a table for train and validation, and plots validation
-> figures/mace_vs_reference_validation.png

Error = MACE minus reference. Two baselines are scored on the same trimers:
always guessing zero, and always guessing the average reference energy of the
training set (the training average is used for validation too).

Rows are matched by trimer_index, never by position. The q-AQUA file holds every
trimer in one piece, so it is read whole, but only train and validation
energies are kept; test and far energies are dropped at once and never used.

Run from the project folder:  .venv/bin/python -m analysis.mace_error
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.qaqua import load_qaqua
from src.threebody import three_body_energy

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "results" / "qaqua_mace" / "medium" / "train-validation"
SPLIT = ROOT / "data" / "splits" / "qaqua_split.csv"
OUT = ROOT / "figures" / "mace_vs_reference_validation.png"
SETS = ("train", "validation")
INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e7e7e7", "#257de0"


def load_mace():
    """Return {trimer_index: MACE three-body energy}."""
    energies = {}
    for path in sorted(CHUNKS.glob("chunk_*.npz")):
        with np.load(path) as saved:
            if str(saved["energy_units"]) != "kcal/mol":
                raise ValueError(f"{path}: energies are not in kcal/mol")
            labels = [str(label) for label in saved["piece_labels"]]
            for index, row in zip(saved["trimer_index"], saved["energies"]):
                if int(index) in energies:
                    raise ValueError(f"trimer {index} appears twice")
                energies[int(index)] = three_body_energy(dict(zip(labels, row)))
    return energies


def load_reference():
    """Return {set name: {trimer_index: reference energy}} for SETS only."""
    everything = load_qaqua().energies
    reference = {name: {} for name in SETS}
    with SPLIT.open() as handle:
        for row in csv.DictReader(handle):
            if row["set"] in SETS:
                index = int(row["index"])
                reference[row["set"]][index] = everything[index]
    return reference


def matched(mace, reference):
    """Return (indices, MACE, reference) arrays, paired by trimer index."""
    indices = sorted(reference)
    missing = [i for i in indices if i not in mace]
    if missing:
        raise ValueError(f"{len(missing)} trimers have no MACE energy")
    return (np.array(indices),
            np.array([mace[i] for i in indices]),
            np.array([reference[i] for i in indices]))


def mae(errors):
    return np.abs(errors).mean()


def rmse(errors):
    return np.sqrt((errors**2).mean())


def plot(mace, reference):
    """MACE against reference with a y = x line, equal scales on both axes."""
    both = np.concatenate([mace, reference])
    pad = 0.04 * (both.max() - both.min())
    limits = (both.min() - pad, both.max() + pad)

    fig, ax = plt.subplots(figsize=(6.5, 6.8))
    ax.plot(limits, limits, color=INK, linewidth=1, zorder=3, label="y = x")
    ax.scatter(reference, mace, s=14, color=BLUE, alpha=0.35, linewidths=0,
               zorder=2, label="One trimer")
    ax.set(xlim=limits, ylim=limits, aspect="equal")
    ax.set_xlabel("Reference three-body energy (kcal/mol)", color=MUTED)
    ax.set_ylabel("MACE three-body energy (kcal/mol)", color=MUTED)
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, length=0)
    ax.legend(loc="upper left", frameon=False, labelcolor=INK)
    fig.suptitle(f"Medium MACE-OFF23 on q-AQUA, {len(mace):,} validation trimers",
                 x=0.02, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    plt.close(fig)


def main():
    mace, reference = load_mace(), load_reference()
    if set(mace) != set().union(*reference.values()):
        raise ValueError("MACE files do not hold exactly the train and validation trimers")
    train_average = np.mean(list(reference["train"].values()))

    print("Medium MACE-OFF23, q-AQUA three-body energies, kcal/mol")
    print(f"training-set average reference energy: {train_average:.4f}")
    for name in SETS:
        indices, predicted, true = matched(mace, reference[name])
        errors = predicted - true
        worst = np.abs(errors).argmax()
        print(f"\n{name}: {len(errors)} trimers")
        print(f"  {'':24s}{'MAE':>9s}{'RMSE':>9s}")
        for label, e in (("MACE", errors), ("always zero", -true),
                         ("always training average", train_average - true)):
            print(f"  {label:24s}{mae(e):9.4f}{rmse(e):9.4f}")
        print(f"  MACE mean signed error  {errors.mean():+9.4f}")
        print(f"  MACE largest error      {errors[worst]:+9.4f}  "
              f"(trimer {indices[worst]}: MACE {predicted[worst]:.4f}, "
              f"reference {true[worst]:.4f})")
        if name == "validation":
            plot(predicted, true)
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
