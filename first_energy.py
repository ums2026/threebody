"""Setup check: print the MACE-OFF23 (small) energy of one water molecule.

Run from the project folder:  .venv/bin/python first_energy.py
"""

from ase.build import molecule
from mace.calculators import mace_off

water = molecule("H2O")  # ASE's built-in geometry; not relaxed with MACE
water.calc = mace_off(model="small", device="cpu")

energy = water.get_potential_energy()  # ASE energies are in eV
print(f"{water.get_chemical_formula()} energy: {energy:.6f} eV")
