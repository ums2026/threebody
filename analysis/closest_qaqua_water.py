"""For the 3B-69 water trimers, find the closest q-AQUA trimers by shape.

Each trimer is described by its 36 atom-atom distances, sorted within each pair
type (3 O-O, 18 O-H, 15 H-H), so rotation and atom order do not matter. Mirror
images look identical, which is right here: they have the same energy. Closeness
is the RMS difference between the two lists, in angstrom; the largest single
difference is also given.

Reference energies are looked up only for train and validation trimers. For any
other set only its name is printed.

Run from the project folder:  .venv/bin/python -m analysis.closest_qaqua_water
"""

import csv

import numpy as np
from scipy.spatial.distance import cdist

from src.qaqua import load_qaqua
from src.run_3b69_mace import geometry_files, read_trimer
from src.run_qaqua_mace import SPLIT
from src.training_data_3b69 import load_reference

ENERGY_ALLOWED = ("train", "validation")


def fingerprint(positions, elements):
    """Return (n, 36) distances for (n, 9, 3) positions, sorted within each pair type."""
    first, second = np.triu_indices(9, k=1)
    distances = np.linalg.norm(positions[:, first] - positions[:, second], axis=-1)
    oxygens = (elements[first] == "O").astype(int) + (elements[second] == "O")
    return np.hstack([np.sort(distances[:, oxygens == n], axis=1) for n in (2, 1, 0)])


def main():
    data = load_qaqua()
    with SPLIT.open() as handle:
        sets = np.array([row["set"] for row in csv.DictReader(handle)])  # row = index
    if len(sets) != len(data.positions):
        raise ValueError("the split and the q-AQUA file have different lengths")
    qaqua = fingerprint(data.positions, data.elements)
    reference, files = load_reference(), geometry_files()

    def describe(label, trimer_id, own, places):
        rms = np.sqrt(((qaqua[places] - own) ** 2).mean(axis=1))
        best = places[rms.argmin()]
        text = (f"  {label:18s}q-AQUA {best:5d}  {sets[best]:14s}RMS {rms.min():.4f} A, "
                f"largest {np.abs(qaqua[best] - own).max():.4f} A")
        if sets[best] in ENERGY_ALLOWED:
            here, there = reference[trimer_id][1], data.energies[best]
            text += f", energy {there:.3f}, minus 3B-69's {here:.3f} = {there - here:+.3f} kcal/mol"
        print(text)

    for trimer_id in ("01a", "01b", "01c"):
        atoms = read_trimer(files[trimer_id])
        own = fingerprint(atoms.positions[None], np.array(atoms.get_chemical_symbols()))[0]
        print(trimer_id)
        describe("closest of all", trimer_id, own, np.arange(len(sets)))
        describe("closest in train", trimer_id, own, np.flatnonzero(sets == "train"))

    # For scale: how far validation trimers are from their closest training trimer.
    train, validation = qaqua[sets == "train"], qaqua[sets == "validation"]
    nearest = np.concatenate([cdist(part, train).min(axis=1)
                              for part in np.array_split(validation, 8)]) / np.sqrt(36)
    low, middle, high = np.percentile(nearest, (5, 50, 95))
    print(f"\nscale: validation trimers to their closest training trimer, RMS: "
          f"median {middle:.4f} A, 5th-95th percentile {low:.4f}-{high:.4f} A")


if __name__ == "__main__":
    main()
