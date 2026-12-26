"""Load the q-AQUA water three-body dataset (data/qaqua/3b_data.xyz).

File format, repeated for every trimer (11 lines):
    9
    <three-body energy>
    <element> <x> <y> <z>      (9 lines, order H H H H H H O O O)

The source README states hartree and angstrom. This module is the ONLY place
where these energies are converted; everything it returns is in kcal/mol.
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np

DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "qaqua" / "3b_data.xyz"

HARTREE_TO_KCAL_MOL = 627.5094740631  # CODATA 2018 hartree, 1 cal = 4.184 J

ATOMS_PER_TRIMER = 9
LINES_PER_TRIMER = ATOMS_PER_TRIMER + 2
ELEMENTS = ("H",) * 6 + ("O",) * 3


class QAquaTrimers(NamedTuple):
    positions: np.ndarray  # (n, 9, 3), angstrom, atom order as in the file
    elements: np.ndarray  # (9,), the same for every trimer
    energies: np.ndarray  # (n,), three-body energy, kcal/mol


def load_qaqua(path=DEFAULT_PATH):
    """Read every trimer, in file order. Raise ValueError if the format is off."""
    lines = Path(path).read_text().splitlines()
    if not lines or len(lines) % LINES_PER_TRIMER:
        raise ValueError(
            f"{path}: {len(lines)} lines is not a multiple of {LINES_PER_TRIMER}"
        )

    counts = {line.strip() for line in lines[::LINES_PER_TRIMER]}
    if counts != {str(ATOMS_PER_TRIMER)}:
        raise ValueError(f"{path}: unexpected atom-count lines {sorted(counts)[:5]}")

    energies_hartree = np.array(lines[1::LINES_PER_TRIMER], dtype=float)
    atom_rows = np.array(
        [line.split() for i, line in enumerate(lines) if i % LINES_PER_TRIMER > 1]
    )
    symbols = atom_rows[:, 0].reshape(-1, ATOMS_PER_TRIMER)
    wrong = np.flatnonzero((symbols != np.array(ELEMENTS)).any(axis=1))
    if wrong.size:
        raise ValueError(f"{path}: trimer {wrong[0]} is not ordered {' '.join(ELEMENTS)}")

    positions = atom_rows[:, 1:].astype(float).reshape(-1, ATOMS_PER_TRIMER, 3)
    if not (np.isfinite(positions).all() and np.isfinite(energies_hartree).all()):
        raise ValueError(f"{path}: contains non-finite numbers")

    return QAquaTrimers(
        positions=positions,
        elements=np.array(ELEMENTS),
        energies=energies_hartree * HARTREE_TO_KCAL_MOL,
    )
