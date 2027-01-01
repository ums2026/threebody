"""Three-body exchange: what happens when three frozen molecules are pushed together.

Electrons of the same spin may not share the same space. So when electron clouds overlap,
they must rearrange, and with three molecules that is not a sum of pairs. Each molecule
keeps its own electrons here, so there is no polarization. The plain attraction and
repulsion between charges is a sum of pairs and cancels, which leaves only exchange.
"""
import numpy as np
from pyscf import gto, scf

HARTREE = 627.5095  # kcal/mol


def build(elements, positions, basis):
    atoms = [(e, tuple(p)) for e, p in zip(elements, positions)]
    return gto.M(atom=atoms, basis=basis, unit="Angstrom", verbose=0)


def frozen_orbitals(elements, positions, basis):
    """Hartree-Fock orbitals that hold electrons in one molecule alone."""
    calculation = scf.RHF(build(elements, positions, basis)).density_fit()
    calculation.conv_tol = 1e-10
    calculation.kernel()
    if not calculation.converged:
        raise RuntimeError("Hartree-Fock did not converge")
    return calculation.mo_coeff[:, calculation.mo_occ > 0]


def frozen_energy(elements, positions, orbitals, basis):
    """Energy of some molecules put together, changing their orbitals only to stop the overlap."""
    molecule = build(elements, positions, basis)
    together = np.zeros((molecule.nao, sum(part.shape[1] for part in orbitals)))
    row = column = 0
    for part in orbitals:
        together[row:row + part.shape[0], column:column + part.shape[1]] = part
        row, column = row + part.shape[0], column + part.shape[1]
    overlap = together.T @ molecule.intor("int1e_ovlp") @ together
    size, direction = np.linalg.eigh(overlap)
    together = together @ (direction / np.sqrt(size)) @ direction.T
    return scf.RHF(molecule).density_fit().energy_tot(dm=2 * together @ together.T)


def three_body_exchange(elements, positions, molecule, basis="aug-cc-pvdz"):
    """ABC minus AB, AC and BC, plus A, B and C. In kcal/mol."""
    elements, positions = np.asarray(elements), np.asarray(positions, dtype=float)
    atoms = {name: np.flatnonzero(molecule == name) for name in "ABC"}
    orbitals = {name: frozen_orbitals(elements[i], positions[i], basis) for name, i in atoms.items()}

    def energy(names):
        order = np.concatenate([atoms[name] for name in names])
        return frozen_energy(elements[order], positions[order], [orbitals[name] for name in names], basis)

    total = energy("ABC") - energy("AB") - energy("AC") - energy("BC") + energy("A") + energy("B") + energy("C")
    return HARTREE * total
