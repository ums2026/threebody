"""Split a trimer into the seven pieces needed for a three-body analysis.

Given a trimer ABC, return: ABC, AB, AC, BC, A, B, C.

How molecules are identified: two atoms are bonded if they are closer than the
sum of their covalent radii plus a tolerance. Atoms joined by a chain of bonds
belong to the same molecule. Geometries are never relaxed or changed.
"""

from ase.data import covalent_radii

# Extra distance allowed beyond the summed covalent radii, in angstrom.
# Radii: Cordero et al. 2008, doi:10.1039/B801115J (via ASE).
# Tolerance: 0.4-0.45 A is standard in crystallography.
TOLERANCE = 0.4


def is_bonded(atoms, i, j):
    """Return True if atoms i and j are close enough to be bonded."""
    distance = atoms.get_distance(i, j)
    radius_i = covalent_radii[atoms.numbers[i]]
    radius_j = covalent_radii[atoms.numbers[j]]
    return distance - (radius_i + radius_j) < TOLERANCE


def find_molecules(atoms):
    """Return a list of molecules, each a sorted list of atom indices."""
    molecules = []
    used = set()

    for start in range(len(atoms)):
        if start in used:
            continue

        molecule = {start}
        to_check = [start]

        while to_check:
            current = to_check.pop()
            for other in range(len(atoms)):
                if is_bonded(atoms, current, other) and other not in molecule:
                    molecule.add(other)
                    to_check.append(other)

        used.update(molecule)
        molecules.append(sorted(molecule))

    return molecules


def subsystems(trimer):
    """Return the seven pieces of a trimer, labelled."""
    molecules = find_molecules(trimer)
    if len(molecules) != 3:
        raise ValueError(f"Expected 3 molecules, found {len(molecules)}")
    a, b, c = molecules

    return {
        "A": trimer[a],
        "B": trimer[b],
        "C": trimer[c],
        "AB": trimer[a + b],
        "AC": trimer[a + c],
        "BC": trimer[b + c],
        "ABC": trimer[a + b + c],
    }
