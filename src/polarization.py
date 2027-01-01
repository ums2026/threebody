"""Three-body polarization energy from charges, dipoles and polarizabilities.

Units: positions in angstrom, charges in e, dipoles in e*angstrom,
polarizabilities in cubic angstrom, energies in kcal/mol.
"""
import numpy as np

COULOMB = 332.0637  # turns e*e/angstrom into kcal/mol
DAMPING = 0.39  # weakens the field at very short range (the AMOEBA value)


def fields_between(positions, polarizabilities, molecule, damping=DAMPING):
    """How much field each atom's charge and dipole make at every other atom.

    Atoms in the same molecule do not act on each other.
    """
    apart = positions[:, None] - positions[None]
    distance = np.linalg.norm(apart, axis=-1)
    other = molecule[:, None] != molecule[None]
    distance = np.where(other, distance, 1.0)

    size = (polarizabilities[:, None] * polarizabilities[None]) ** 0.5
    # An atom with no polarizability has size 0. The floor avoids 0/0 and leaves its pairs undamped.
    close = damping * distance ** 3 / np.maximum(size, 1e-10)
    weaken3 = np.where(other, 1 - np.exp(-close), 0.0)
    weaken5 = np.where(other, 1 - (1 + close) * np.exp(-close), 0.0)

    from_charge = (weaken3 / distance ** 3)[..., None] * apart
    outer = apart[..., :, None] * apart[..., None, :]
    from_dipole = 3 * (weaken5 / distance ** 5)[..., None, None] * outer
    from_dipole -= (weaken3 / distance ** 3)[..., None, None] * np.eye(3)
    return from_charge, from_dipole


def polarization_energy(positions, charges, dipoles, polarizabilities, molecule, damping=DAMPING):
    """Energy gained when the molecules shift each other's electrons."""
    from_charge, from_dipole = fields_between(positions, polarizabilities, molecule, damping)
    field = np.einsum("ijx,j->ix", from_charge, charges)
    field += np.einsum("ijxy,jy->ix", from_dipole, dipoles)

    # Each induced dipole feels the fixed charges AND the other induced dipoles:
    #   induced = polarizability * (field + from_dipole @ induced)
    # Moving induced to one side gives equations we can solve exactly.
    n = len(positions)
    pull = polarizabilities[:, None, None, None] * from_dipole
    matrix = np.eye(3 * n) - pull.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    start = (polarizabilities[:, None] * field).reshape(3 * n)
    induced = np.linalg.solve(matrix, start).reshape(n, 3)
    return -0.5 * COULOMB * (induced * field).sum()


def three_body_polarization(positions, charges, dipoles, polarizabilities, molecule, damping=DAMPING):
    """Polarization of ABC minus AB, AC and BC. One molecule alone has none."""
    def energy(names):
        keep = np.isin(molecule, list(names))
        return polarization_energy(positions[keep], charges[keep], dipoles[keep],
                                   polarizabilities[keep], molecule[keep], damping)
    return energy("ABC") - energy("AB") - energy("AC") - energy("BC")
