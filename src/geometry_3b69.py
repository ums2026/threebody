"""Geometries of the 69 trimers in 3B-69. Energies are never read here."""
from typing import NamedTuple

import numpy as np

from src.decompose import find_molecules
from src.run_3b69_mace import geometry_files, read_trimer


class Trimer(NamedTuple):
    trimer_id: str
    crystal: str  # two digits, such as "02"
    elements: list  # chemical symbols
    positions: np.ndarray  # (n, 3), angstrom
    molecule: np.ndarray  # (n,), "A", "B" or "C"


def label_molecules(atoms):
    """The molecule of each atom, named in the same order as src/decompose.py."""
    molecules = find_molecules(atoms)
    if len(molecules) != 3:
        raise ValueError(f"Expected 3 molecules, found {len(molecules)}")
    names = np.full(len(atoms), "", dtype="<U1")
    for name, members in zip("ABC", molecules):
        names[members] = name
    return names


def load_geometries():
    """All 69 trimers, sorted by id, which is the order load_3b69 uses."""
    trimers = []
    for trimer_id, path in geometry_files().items():
        atoms = read_trimer(path)  # skips the comment line, in case it has an energy
        trimers.append(Trimer(trimer_id, trimer_id[:2], list(atoms.symbols),
                              atoms.get_positions(), label_molecules(atoms)))
    return trimers
