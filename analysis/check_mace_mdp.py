"""Check the charges and dipoles MACE-MDP gives for one water and one formaldehyde.

Prints each atom's charge and atomic dipole, and each molecule's total dipole and
polarizability. No reference energies are used.

MACE-MDP: https://github.com/Nilsgoe/MACE-MDP, commit 91ca314 (2026-04-27),
models/MACE-MDP.model, Academic Software License. The model gives dipoles in
e*angstrom and polarizabilities in e*angstrom^2/V (its README). The calculator
returns charges but not atomic dipoles, so those are read from the model's own output.

By construction the model shifts its charges to add up to the molecule's charge, and
builds its total dipole from the charges and atomic dipoles. So the first two checks
test our reading of the units and output, not how accurate the model is. The
comparison with measured dipoles tests accuracy.

Run from the project folder, on a compute node:
    .venv/bin/python -W ignore -m analysis.check_mace_mdp
"""

import hashlib
from pathlib import Path

import numpy as np
from ase import Atoms
from mace.calculators import mace_mdp

MODEL = Path.home() / ".cache" / "mace" / "MACE-MDP.model"
SHA256 = "126f8d1602549e6fa0df775c701a5119ddeb0e3738202af8e7aa736de6c2b692"
DEBYE = 4.80320  # 1 e*angstrom in debye
CUBIC_ANGSTROM = 14.39964  # 1 e*angstrom^2/V in cubic angstrom


def bent(center, end, length, angle):
    """Positions of two end atoms around a center at the origin, opening along +z."""
    half = np.radians(angle / 2)
    x, z = length * np.sin(half), length * np.cos(half)
    return [center, end, end], [[0, 0, 0], [x, 0, z], [-x, 0, z]]


def molecules():
    """Measured gas-phase shapes, typed in: (atoms, measured dipole in debye)."""
    symbols, positions = bent("O", "H", 0.9572, 104.52)
    water = Atoms(symbols, positions)
    symbols, positions = bent("C", "H", 1.111, 116.1)
    formaldehyde = Atoms([*symbols, "O"], [*positions, [0, 0, -1.205]])
    return {"water": (water, 1.85), "formaldehyde": (formaldehyde, 2.33)}


def main():
    found = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    if found != SHA256:
        raise SystemExit(f"{MODEL} has checksum {found}, not the recorded one")
    calculator = mace_mdp(model=MODEL, device="cpu", default_dtype="float64")
    output = {}
    calculator.models[0].register_forward_hook(lambda model, inputs, out: output.update(out))
    print(f"MACE-MDP, sha256 {found[:12]}..., cutoff {calculator.r_max} A")

    for name, (atoms, measured) in molecules().items():
        output.clear()
        atoms.calc = calculator
        total = calculator.get_property("dipole", atoms)
        polarizability = calculator.get_property("polarizability", atoms) * CUBIC_ANGSTROM
        charges = output["charges"].detach().numpy()
        dipoles = output["atomic_dipoles"].detach().numpy()
        rebuilt = charges @ atoms.positions + dipoles.sum(axis=0)

        print(f"\n{name}\n  atom      position (A)               charge (e)   atomic dipole (e*A)")
        for symbol, place, q, mu in zip(atoms.symbols, atoms.positions, charges, dipoles):
            print(f"  {symbol:4s}" + "".join(f"{x:8.3f}" for x in place) + f"{q:+15.4f}   "
                  + "".join(f"{x:+9.4f}" for x in mu))
        size = np.linalg.norm(total)
        print(f"  charges add up to {charges.sum():+.1e} e")
        print("  total dipole            " + "".join(f"{x:+9.4f}" for x in total)
              + f" e*A, size {size:.4f} e*A = {size * DEBYE:.3f} D (measured {measured} D)")
        print("  charges and dipoles give" + "".join(f"{x:+9.4f}" for x in rebuilt)
              + f" e*A, largest difference {np.abs(rebuilt - total).max():.1e}")
        print("  polarizability (A^3):")
        for row in polarizability:
            print("   " + "".join(f"{x:+9.4f}" for x in row))
        print(f"  average polarizability {np.trace(polarizability) / 3:.4f} A^3")


if __name__ == "__main__":
    main()
