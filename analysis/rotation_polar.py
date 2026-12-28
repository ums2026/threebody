"""How much MACE-POLAR-1 energies change when a trimer is turned or shifted.

Exact answer: not at all. Prints changes only, in kcal/mol, with no pass mark. No
reference energies are opened, and E3 itself is not printed.

Run from the project folder, on a compute node:
    .venv-polar/bin/python -W ignore -m analysis.rotation_polar 03b
"""

import sys

import numpy as np
from scipy.spatial.transform import Rotation

from src.decompose import subsystems
from src.run_3b69_mace import LABELS, geometry_files, make_runner, read_trimer
from src.runners.mace import EV_TO_KCAL_MOL
from src.threebody import three_body_energy

PARTS = ("interaction_energy", "electrostatic_energy", "electron_energy")
RANDOM_ROTATIONS = 8

runner = make_runner("MACE-POLAR-1_medium")
trimer = read_trimer(geometry_files()[sys.argv[1]])


def measure(positions):
    """E3, E(ABC), and the parts of E(ABC) that the model reports."""
    atoms = trimer.copy()
    atoms.positions = positions
    pieces = subsystems(atoms)
    energies = {label: runner.energy(pieces[label]) for label in LABELS}
    model = runner.calculator.models[0]
    batch = runner.calculator._atoms_to_batch(runner._prepare(pieces["ABC"]))
    out = model(batch.to_dict(), compute_force=False)
    parts = [float(out[p].sum()) * EV_TO_KCAL_MOL for p in PARTS]
    return np.array([three_body_energy(energies), energies["ABC"], *parts])


x = trimer.positions
start = measure(x)
cases = {"shift 5 A": x + 5.0,
         "turn 90 about z": x @ Rotation.from_euler("z", 90, degrees=True).as_matrix().T}
rng = np.random.default_rng(0)
for i in range(RANDOM_ROTATIONS):
    cases[f"random turn {i}"] = x @ Rotation.random(rng=rng).as_matrix().T
lines = [f"\n{sys.argv[1]}  change in {'E3':>16s}{'E(ABC)':>12s}" + "".join(f"{p[:13]:>15s}" for p in PARTS)]
for name, positions in cases.items():
    d = measure(positions) - start
    lines.append(f"  {name:18s}{d[0]:+12.2e}{d[1]:+12.2e}" + "".join(f"{v:+15.2e}" for v in d[2:]))
print("\n".join(lines), flush=True)
