"""Three-body energy errors of medium MACE-OFF23 on 3B-69, in kcal/mol.

Prints a summary table and all 69 trimers sorted by absolute error, and plots
MACE against reference -> figures/mace_vs_reference_3b69.png

Error = MACE minus reference. "Zero RMSE" is the RMSE of always guessing zero
on the same trimers. MACE and reference are matched by trimer id (01a ... 23c),
never by position. The dispersion groups Low, Medium and High are the ones given
in the 3B-69 dataset file.

Run from the project folder:  .venv/bin/python -m analysis.mace_error_3b69
"""

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from analysis.mace_error import mae, rmse
from src.threebody import three_body_energy

ROOT = Path(__file__).resolve().parents[1]
MACE = ROOT / "results" / "3b69_mace" / "medium" / "all_trimers.npz"
REFERENCE = ROOT / "data" / "3b69" / "3b69_dataset.yaml"
OUT = ROOT / "figures" / "mace_vs_reference_3b69.png"
GROUPS = {"L": "Low", "M": "Medium", "H": "High"}
GROUP_SIZES = {"Low": 27, "Medium": 21, "High": 21}  # from data/README.md
BLIND = 1e-6  # kcal/mol
STYLE = {"Low": ("#257de0", "o"), "Medium": ("#f47230", "s"), "High": ("#00b894", "^")}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


class DatasetLoader(yaml.SafeLoader):
    """Safe loader that reads the file's Ruby objects as plain dictionaries."""


DatasetLoader.add_multi_constructor(
    "!ruby/object:", lambda loader, suffix, node: loader.construct_mapping(node, deep=True))


def load_mace(path=MACE):
    """Return {trimer id: (molecule from the geometry file name, three-body energy)}."""
    with np.load(path) as saved:
        if str(saved["energy_units"]) != "kcal/mol":
            raise ValueError(f"{path}: energies are not in kcal/mol")
        labels = saved["piece_labels"].tolist()
        return {trimer_id: (Path(name).stem[4:], three_body_energy(dict(zip(labels, row))))
                for trimer_id, name, row in zip(saved["trimer_id"].tolist(),
                                                saved["file_name"].tolist(),
                                                saved["energies"].tolist())}


def load_reference():
    """Return {trimer id: (group, reference three-body energy)}."""
    items = yaml.load(REFERENCE.read_text(encoding="utf-8"), Loader=DatasetLoader)["items"]
    reference = {}
    for item in items:
        trimer_id = item["geometry"].removeprefix("3b69:")
        if trimer_id in reference:
            raise ValueError(f"trimer {trimer_id} appears twice")
        # The file's own name for the item, "1a water", must be the same trimer.
        if item["name"].split()[0].zfill(3) != trimer_id:
            raise ValueError(f"{item['name']!r} points to geometry {trimer_id}")
        reference[trimer_id] = (GROUPS[item["group"]], float(item["reference_value"]))
    return reference


def match(mace, reference):
    """Return one dictionary per trimer, joined by trimer id."""
    if set(mace) != set(reference) or len(mace) != 69:
        raise ValueError("MACE and reference do not hold the same 69 trimers")
    rows = []
    for trimer_id, (molecule, energy) in mace.items():
        group, true = reference[trimer_id]
        rows.append({"id": trimer_id, "molecule": molecule, "group": group,
                     "reference": true, "mace": energy, "error": energy - true})
    if Counter(row["group"] for row in rows) != GROUP_SIZES:
        raise ValueError("dispersion group sizes do not match data/README.md")
    return rows


def print_summary(rows):
    water = [r for r in rows if r["molecule"] == "water"]
    other = [r for r in rows if r["molecule"] != "water"]
    if (len(water), len(other)) != (3, 66):
        raise ValueError(f"expected 3 water and 66 other trimers, got {len(water)}, {len(other)}")
    subsets = {"non-water": other, "water": water}
    subsets |= {f"{g}, non-water": [r for r in other if r["group"] == g] for g in STYLE}

    print(f"{'':19s}{'trimers':>8s}{'MAE':>9s}{'RMSE':>9s}{'zero RMSE':>11s}"
          f"{'mean signed':>13s}{'largest':>10s}")
    for name, subset in subsets.items():
        errors = np.array([r["error"] for r in subset])
        true = np.array([r["reference"] for r in subset])
        worst = np.abs(errors).argmax()
        print(f"{name:19s}{len(subset):8d}{mae(errors):9.4f}{rmse(errors):9.4f}{rmse(-true):11.4f}"
              f"{errors.mean():+13.4f}{errors[worst]:+10.4f}  ({subset[worst]['id']})")


def print_trimers(rows):
    print(f"\n{'id':5s}{'molecule':24s}{'group':8s}{'reference':>10s}{'MACE':>10s}{'error':>10s}")
    for r in sorted(rows, key=lambda r: -abs(r["error"])):
        print(f"{r['id']:5s}{r['molecule']:24s}{r['group']:8s}{r['reference']:10.3f}"
              f"{r['mace']:10.4f}{r['error']:+10.4f}")
    blind = [r["id"] for r in rows if abs(r["mace"]) < BLIND]
    print(f"\nblind (MACE three-body energy below {BLIND:g} kcal/mol in size): "
          f"{len(blind)} of {len(rows)}: {' '.join(blind) or 'none'}")


def plot(rows):
    """MACE against reference with a y = x line, equal scales, colored by group."""
    values = np.array([[r["reference"], r["mace"]] for r in rows])
    pad = 0.05 * (values.max() - values.min())
    limits = (values.min() - pad, values.max() + pad)

    fig, ax = plt.subplots(figsize=(6.5, 6.8))
    ax.plot(limits, limits, color=INK, linewidth=1, zorder=2, label="y = x")
    for group, (color, marker) in STYLE.items():
        x, y = np.array([[r["reference"], r["mace"]] for r in rows if r["group"] == group]).T
        ax.scatter(x, y, s=42, color=color, marker=marker, edgecolors="white", linewidths=0.8,
                   zorder=3, label=f"{group} dispersion ({len(x)})")
    ax.set(xlim=limits, ylim=limits, aspect="equal")
    ax.set_xlabel("Reference three-body energy (kcal/mol)", color=MUTED)
    ax.set_ylabel("MACE three-body energy (kcal/mol)", color=MUTED)
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, length=0)
    ax.legend(loc="upper left", frameon=False, labelcolor=INK)
    fig.suptitle(f"Medium MACE-OFF23 on 3B-69, all {len(rows)} trimers",
                 x=0.02, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    plt.close(fig)


def main():
    rows = match(load_mace(), load_reference())
    print("Medium MACE-OFF23, 3B-69 three-body energies, kcal/mol\n")
    print_summary(rows)
    print_trimers(rows)
    plot(rows)
    print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
