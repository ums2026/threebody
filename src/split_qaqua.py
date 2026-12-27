"""Decide which q-AQUA water trimers are used for training and testing.

Rules, chosen from shape only, before seeing any model errors:
  1. Keep a trimer only if find_molecules gives three waters and every O-H bond
     is between 0.75 and 1.25 angstrom.
  2. If the same geometry appears more than once, keep the first copy.
  3. Trimers with an O-O distance above 6.3 angstrom go to a separate test, "far".
  4. The rest are shuffled into 80% train, 10% validation, 10% test.

Run from the project folder:  python -m src.split_qaqua
"""

from collections import Counter
from pathlib import Path

import numpy as np
from ase import Atoms

from src.decompose import find_molecules

DATA = Path("data/qaqua/3b_data.xyz")
OUT = Path("data/splits/qaqua_split.csv")

OH_MIN, OH_MAX = 0.75, 1.25  # angstrom
FAR_OO = 6.3  # angstrom
SEED = 0

SYMBOLS = ["H"] * 6 + ["O"] * 3
WATERS = [[0, 1, 6], [2, 3, 7], [4, 5, 8]]


def read_positions(path):
    """Return an array of shape (number of trimers, 9 atoms, 3)."""
    lines = path.read_text().rstrip().splitlines()
    assert len(lines) % 11 == 0, "expected 11 lines per trimer"
    positions = []
    for start in range(0, len(lines), 11):
        rows = [line.split() for line in lines[start + 2 : start + 11]]
        assert [row[0] for row in rows] == SYMBOLS, f"atom order at line {start}"
        positions.append([[float(x) for x in row[1:4]] for row in rows])
    return np.array(positions)


def is_good_shape(xyz):
    """True for three separate waters with reasonable O-H bonds."""
    for h1, h2, o in WATERS:
        for h in (h1, h2):
            if not OH_MIN <= np.linalg.norm(xyz[h] - xyz[o]) <= OH_MAX:
                return False
    return sorted(find_molecules(Atoms(SYMBOLS, positions=xyz))) == WATERS


def largest_oo(xyz):
    """Largest of the three O-O distances."""
    o1, o2, o3 = xyz[6:]
    return max(np.linalg.norm(o1 - o2), np.linalg.norm(o1 - o3), np.linalg.norm(o2 - o3))


def make_split(positions):
    """Return one label per trimer."""
    labels = [""] * len(positions)
    seen = set()
    remaining = []

    for i, xyz in enumerate(positions):
        key = (np.round(xyz, 5) + 0.0).tobytes()
        if not is_good_shape(xyz):
            labels[i] = "excluded_shape"
        elif key in seen:
            labels[i] = "excluded_copy"
        elif largest_oo(xyz) > FAR_OO:
            labels[i] = "far"
        else:
            remaining.append(i)
        seen.add(key)

    shuffled = np.random.default_rng(SEED).permutation(remaining)
    n_train = int(0.8 * len(shuffled))
    n_validation = int(0.1 * len(shuffled))
    for place, i in enumerate(shuffled):
        if place < n_train:
            labels[i] = "train"
        elif place < n_train + n_validation:
            labels[i] = "validation"
        else:
            labels[i] = "test"
    return labels


if __name__ == "__main__":
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists. The split must not change.")
    labels = make_split(read_positions(DATA))
    assert all(labels)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("index,set\n" + "".join(f"{i},{s}\n" for i, s in enumerate(labels)))
    for name, count in sorted(Counter(labels).items()):
        print(f"{name:16s}{count:7d}")
    print(f"{'total':16s}{len(labels):7d}")
