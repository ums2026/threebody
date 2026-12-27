"""Geometry of the trimers with the largest MACE errors. Reads only.

For the 10 largest absolute errors in train and in validation: energies in
kcal/mol, distances in angstrom. The last row is the median of each column over
all train trimers, with the absolute error in the error column.

No trimers are removed. Test and far trimers are never used.

Run from the project folder:  .venv/bin/python -m analysis.largest_errors
"""

import numpy as np

from analysis.mace_error import SETS, load_mace, load_reference, matched
from src.qaqua import load_qaqua
from src.split_qaqua import WATERS

COUNT = 10
COLUMNS = ("reference", "MACE", "error", "O-O min", "O-O max", "inter min",
           "O-H min", "O-H max")

# Which water each atom belongs to. The split kept only trimers where
# find_molecules gives exactly these groups.
WATER_OF = np.empty(9, dtype=int)
for number, atoms in enumerate(WATERS):
    WATER_OF[atoms] = number
IS_O = np.arange(9) >= 6

FIRST, SECOND = np.triu_indices(9, k=1)  # the 36 atom pairs, each once
SAME = WATER_OF[FIRST] == WATER_OF[SECOND]
OO = IS_O[FIRST] & IS_O[SECOND]
OH = SAME & (IS_O[FIRST] != IS_O[SECOND])
assert (OO.sum(), OH.sum(), (~SAME).sum()) == (3, 6, 27)


def distances(positions):
    """Return the five distance columns, one row per trimer."""
    d = np.linalg.norm(positions[:, FIRST] - positions[:, SECOND], axis=-1)
    return np.column_stack([d[:, OO].min(1), d[:, OO].max(1), d[:, ~SAME].min(1),
                            d[:, OH].min(1), d[:, OH].max(1)])


def show(name, values):
    print(f"{name:>8}" + "".join(f"{v:11.4f}" for v in values))


def main():
    mace, reference = load_mace(), load_reference()
    all_positions = load_qaqua().positions
    header = f"{'index':>8}" + "".join(f"{c:>11}" for c in COLUMNS)
    tables = {}
    for name in SETS:
        indices, predicted, true = matched(mace, reference[name])
        table = np.column_stack([true, predicted, predicted - true,
                                 distances(all_positions[indices])])
        tables[name] = table
        print(f"\n{name}: {COUNT} largest absolute errors of {len(table)}\n{header}")
        for place in np.argsort(-np.abs(table[:, 2]))[:COUNT]:
            show(indices[place], table[place])

    typical = tables["train"].copy()
    typical[:, 2] = np.abs(typical[:, 2])
    print(f"\nmedian over all {len(typical)} train trimers (error column: absolute error)")
    print(header)
    show("median", np.median(typical, axis=0))


if __name__ == "__main__":
    main()
