"""Charges, dipoles and polarizabilities of one molecule, from a quantum calculation."""
import numpy as np
from pyscf import df, dft, gto
from scipy.optimize import nnls

BOHR = 0.529177210903  # angstrom
RADIUS = {"H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52}  # van der Waals, angstrom
SHELLS = (1.4, 1.6, 1.8, 2.0, 2.5, 3.0)
RESTRAINT = 1e-3


def solve_electrons(elements, positions, basis, field=(0.0, 0.0, 0.0)):
    """PBE0 calculation, with an outside electric field if one is given."""
    atoms = [(e, tuple(p)) for e, p in zip(elements, positions)]
    molecule = gto.M(atom=atoms, basis=basis, unit="Angstrom", verbose=0)
    calculation = dft.RKS(molecule).density_fit()
    calculation.xc = "pbe0"
    calculation.conv_tol = 1e-10
    calculation.grids.level = 4
    if any(field):
        pull = np.einsum("x,xij->ij", field, molecule.intor("int1e_r"))
        plain = calculation.get_hcore()
        calculation.get_hcore = lambda *args: plain + pull
    calculation.kernel()
    if not calculation.converged:
        raise RuntimeError("the quantum calculation did not converge")
    return molecule, calculation


def points_around(elements, positions, per_atom=120):
    """Points on shells around the molecule, never inside it. Angstrom."""
    k = np.arange(per_atom) + 0.5
    up, turn = 1 - 2 * k / per_atom, np.pi * (1 + 5 ** 0.5) * k
    ring = np.sqrt(1 - up ** 2)
    sphere = np.stack([ring * np.cos(turn), ring * np.sin(turn), up], axis=1)
    radii = np.array([RADIUS[e] for e in elements])
    kept = []
    for shell in SHELLS:
        points = (positions[:, None] + shell * radii[:, None, None] * sphere).reshape(-1, 3)
        distance = np.linalg.norm(points[:, None] - positions[None], axis=-1)
        kept.append(points[(distance > 0.999 * shell * radii).all(axis=1)])
    return np.concatenate(kept)


def electron_potential(molecule, density, points):
    """The potential made by the electrons at each point, in e/angstrom."""
    parts = np.array_split(points / BOHR, max(1, len(points) // 200))
    return -np.concatenate([
        np.einsum("ijp,ij->p", df.incore.aux_e2(molecule, gto.fakemol_for_charges(part)), density)
        for part in parts]) / BOHR


def potential_at(molecule, density, points):
    """The full electric potential, electrons plus nuclei, in e/angstrom."""
    apart = points[:, None] - molecule.atom_coords()[None] * BOHR
    nuclei = (molecule.atom_charges() / np.linalg.norm(apart, axis=-1)).sum(axis=1)
    return nuclei + electron_potential(molecule, density, points)


def model_matrix(points, positions):
    """Potential made by a charge of 1, and by dipoles of 1, on each atom."""
    apart = points[:, None] - positions[None]
    distance = np.linalg.norm(apart, axis=-1)
    from_dipoles = apart / distance[..., None] ** 3
    return np.concatenate([1 / distance, from_dipoles.reshape(len(points), -1)], axis=1)


def fit_charges_and_dipoles(points, potential, positions):
    """Charges and dipoles that best copy the real potential, with total charge 0."""
    n = len(positions)
    matrix = model_matrix(points, positions)
    scale = np.linalg.norm(matrix, axis=0).mean()
    normal = matrix.T @ matrix + (RESTRAINT * scale) ** 2 * np.eye(4 * n)
    total = np.concatenate([np.ones(n), np.zeros(3 * n)])
    system = np.block([[normal, total[:, None]], [total[None], np.zeros((1, 1))]])
    answer = np.linalg.solve(system, np.append(matrix.T @ potential, 0.0))[:-1]
    miss = matrix @ answer - potential
    return answer[:n], answer[n:].reshape(n, 3), np.sqrt((miss ** 2).mean() / (potential ** 2).mean())


def fit_polarizabilities(points, changes, positions, total):
    """Each atom's share of the polarizability.

    changes[k] is how the potential changes per unit of field along axis k. In a field,
    each atom gains a dipole (its polarizability x field). Find the shares, none below
    zero and adding up to the total, whose dipoles best copy that change.
    """
    from_dipoles = model_matrix(points, positions)[:, len(positions):].reshape(len(points), -1, 3)
    matrix = np.concatenate([from_dipoles[..., axis] for axis in range(3)])
    strict = 1000 * np.linalg.norm(matrix, axis=0).mean()  # makes the shares add up to the total
    shares, _ = nnls(np.vstack([matrix, np.full(len(positions), strict)]),
                     np.append(np.concatenate(changes), strict * total))
    return shares


def monomer_properties(elements, positions, basis="aug-cc-pvtz", step=0.002):
    """Everything polarization.py needs for one neutral molecule."""
    positions = np.asarray(positions, dtype=float)
    molecule, calculation = solve_electrons(elements, positions, basis)
    points = points_around(elements, positions)
    potential = potential_at(molecule, calculation.make_rdm1(), points)
    charges, dipoles, miss = fit_charges_and_dipoles(points, potential, positions)

    # Push the electrons both ways along x, y and z. See how the dipole and the potential change.
    columns, changes = [], []
    for field in step * np.eye(3):
        ahead, behind = [solve_electrons(elements, positions, basis, sign * field)[1] for sign in (+1, -1)]
        dipole_change = ahead.dip_moment(unit="AU", verbose=0) - behind.dip_moment(unit="AU", verbose=0)
        density_change = ahead.make_rdm1() - behind.make_rdm1()
        columns.append(dipole_change / (2 * step))
        # The nuclei do not move, so only the electrons change the potential.
        changes.append(electron_potential(molecule, density_change, points) / (2 * step / BOHR ** 2))
    total = np.trace(np.array(columns)) / 3 * BOHR ** 3
    return {
        "charges": charges,
        "dipoles": dipoles,
        "polarizabilities": fit_polarizabilities(points, changes, positions, total),
        "total_polarizability": total,
        "dipole": calculation.dip_moment(unit="Debye", verbose=0),
        "fit_error": miss,
        "energy": calculation.e_tot,
    }
