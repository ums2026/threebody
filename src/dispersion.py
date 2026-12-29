"""Three-body dispersion (Axilrod-Teller-Muto), switched off smoothly at short range.

Positions in angstrom, polarizabilities in cubic angstrom, energy in kcal/mol.
"""
import numpy as np

BOHR = 0.529177210903  # angstrom
HARTREE = 627.5095  # kcal/mol
# Free atoms (Tkatchenko and Scheffler 2009), atomic units.
FREE_C6 = {"H": 6.50, "C": 46.6, "N": 24.2, "O": 15.6}
FREE_POLARIZABILITY = {"H": 4.50, "C": 12.0, "N": 7.4, "O": 5.4}
# Sizes for the short-range switch (Huang and Beran 2015), bohr.
SIZE = {"H": 2.63, "C": 3.34, "N": 3.18, "O": 3.07}


def atom_c6(elements, polarizabilities):
    """An atom inside a molecule is squeezed. Its C6 shrinks as its polarizability squared."""
    free_c6 = np.array([FREE_C6[e] for e in elements])
    free = np.array([FREE_POLARIZABILITY[e] for e in elements])
    return free_c6 * (polarizabilities / BOHR ** 3 / free) ** 2


def switch(distance, size_a, size_b):
    """0 when two atoms touch, 1 when they are far apart (Tang-Toennies)."""
    x = (-0.31 * (size_a + size_b) + 3.43) * distance
    term, total = np.ones_like(x), np.ones_like(x)
    for k in range(1, 7):
        term = term * x / k
        total = total + term
    return 1 - total * np.exp(-x)


def three_body_dispersion(elements, positions, polarizabilities, molecule):
    """Sum over every trio of atoms with one atom in each molecule."""
    c6 = atom_c6(elements, polarizabilities)
    size = np.array([SIZE[e] for e in elements])
    a, b, c = [np.flatnonzero(molecule == name) for name in "ABC"]
    distance = np.linalg.norm(positions[:, None] - positions[None], axis=-1) / BOHR
    a, b, c = [part.ravel() for part in np.meshgrid(a, b, c, indexing="ij")]
    ab, bc, ca = distance[a, b], distance[b, c], distance[c, a]

    cos_a = (ab ** 2 + ca ** 2 - bc ** 2) / (2 * ab * ca)
    cos_b = (ab ** 2 + bc ** 2 - ca ** 2) / (2 * ab * bc)
    cos_c = (bc ** 2 + ca ** 2 - ab ** 2) / (2 * bc * ca)
    strength = np.sqrt(c6[a] * c6[b] * c6[c])
    shape = (1 + 3 * cos_a * cos_b * cos_c) / (ab * bc * ca) ** 3
    damp = switch(ab, size[a], size[b]) * switch(bc, size[b], size[c]) * switch(ca, size[c], size[a])
    return HARTREE * (strength * shape * damp).sum()
