"""Geometries of chosen q-AQUA water trimers. Energies are never read here.

load_qaqua also reads every energy, so this takes the atom lines itself. It refuses
any trimer that is not in the training or validation set.
"""
import numpy as np
from ase import Atoms

from src.geometry_3b69 import Trimer, label_molecules
from src.qaqua import ATOMS_PER_TRIMER, DEFAULT_PATH, ELEMENTS, LINES_PER_TRIMER
from src.run_qaqua_mace import trimers_in


def load_water_geometries(indices):
    """The trimers at these places in the q-AQUA file, in the order asked."""
    indices = [int(index) for index in indices]
    refused = set(indices) - set(trimers_in(("train", "validation")))
    if refused:
        raise ValueError(f"not in the training or validation set: {sorted(refused)[:5]}")

    # Each trimer is 11 lines: the number of atoms, the energy (skipped), 9 atoms.
    wanted = set(indices)
    atom_lines = {index: [] for index in wanted}
    with open(DEFAULT_PATH) as file:
        for number, line in enumerate(file):
            index, place = divmod(number, LINES_PER_TRIMER)
            if place > 1 and index in wanted:
                atom_lines[index].append(line.split())

    trimers = []
    for index in indices:
        rows = atom_lines[index]
        elements = [row[0] for row in rows]
        if len(rows) != ATOMS_PER_TRIMER or elements != list(ELEMENTS):
            raise ValueError(f"trimer {index} is not laid out as {' '.join(ELEMENTS)}")
        positions = np.array([[float(x) for x in row[1:4]] for row in rows])
        molecule = label_molecules(Atoms(elements, positions=positions))
        trimers.append(Trimer(str(index), "water", elements, positions, molecule))
    return trimers
