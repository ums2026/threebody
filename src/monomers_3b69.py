"""Quantum calculation for the three single molecules of one 3B-69 trimer.

It uses no three-body energies.
"""
import argparse
import os
from pathlib import Path

import numpy as np
from pyscf import lib

from src.geometry_3b69 import load_geometries
from src.monomer_properties import monomer_properties

parser = argparse.ArgumentParser()
parser.add_argument("number", type=int, help="0 to 68")
parser.add_argument("--basis", default="aug-cc-pvtz")
args = parser.parse_args()
lib.num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))

trimer = load_geometries()[args.number]
OUT = Path("results/monomers_3b69") / args.basis / f"{trimer.trimer_id}.npz"
if OUT.exists():
    raise SystemExit(f"{OUT} already exists. Nothing was changed.")

n = len(trimer.elements)
charges, dipoles, polarizabilities = np.zeros(n), np.zeros((n, 3)), np.zeros(n)
totals, fit_errors, molecule_dipoles = [], [], []
for name in "ABC":
    atoms = np.flatnonzero(trimer.molecule == name)
    result = monomer_properties([trimer.elements[i] for i in atoms], trimer.positions[atoms], args.basis)
    charges[atoms] = result["charges"]
    dipoles[atoms] = result["dipoles"]
    polarizabilities[atoms] = result["polarizabilities"]
    totals.append(result["total_polarizability"])
    fit_errors.append(result["fit_error"])
    molecule_dipoles.append(result["dipole"])
    print(f"{trimer.trimer_id} {name}  atoms {len(atoms):2d}  dipole {np.linalg.norm(result['dipole']):.3f} debye  "
          f"polarizability {totals[-1]:.3f}  fit error {100 * fit_errors[-1]:.1f}%", flush=True)

OUT.parent.mkdir(parents=True, exist_ok=True)
np.savez(OUT, trimer_id=trimer.trimer_id, crystal=trimer.crystal, elements=trimer.elements,
         positions=trimer.positions, molecule=trimer.molecule, charges=charges, dipoles=dipoles,
         polarizabilities=polarizabilities, total_polarizability=totals, fit_error=fit_errors,
         molecule_dipole=molecule_dipoles)
print("finished")
