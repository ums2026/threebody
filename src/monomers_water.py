"""Physics (FIELD) for one task of water trimers. It uses no three-body energies."""
import argparse
import csv
import os
from pathlib import Path

import numpy as np
from pyscf import lib

from src.dispersion import three_body_dispersion
from src.geometry_water import load_water_geometries
from src.monomer_properties import monomer_properties
from src.polarization import three_body_polarization

parser = argparse.ArgumentParser()
parser.add_argument("task", type=int, help="0 to 59")
parser.add_argument("--basis", default="aug-cc-pvtz")
parser.add_argument("--limit", type=int, default=None, help="only this many trimers, for a test")
args = parser.parse_args()
lib.num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))

folder = "monomers_water" if args.limit is None else "monomers_water_test"
OUT = Path("results") / folder / args.basis / f"task_{args.task:02d}.npz"
if OUT.exists():
    raise SystemExit(f"{OUT} already exists. Nothing was changed.")
with open("data/splits/triad_water.csv") as file:
    wanted = [int(row["trimer_index"]) for row in csv.DictReader(file) if int(row["task"]) == args.task]
wanted = wanted[: args.limit]

done = []
for index, trimer in zip(wanted, load_water_geometries(wanted)):
    try:
        parts = []
        for name in "ABC":
            atoms = np.flatnonzero(trimer.molecule == name)
            parts.append((atoms, monomer_properties([trimer.elements[i] for i in atoms],
                                                    trimer.positions[atoms], args.basis)))
    except RuntimeError as problem:
        print(f"skipped water trimer {index}: {problem}", flush=True)
        continue
    n = len(trimer.elements)
    charges, dipoles, polarizabilities = np.zeros(n), np.zeros((n, 3)), np.zeros(n)
    for atoms, result in parts:
        charges[atoms] = result["charges"]
        dipoles[atoms] = result["dipoles"]
        polarizabilities[atoms] = result["polarizabilities"]
    polarization = three_body_polarization(trimer.positions, charges, dipoles, polarizabilities, trimer.molecule)
    dispersion = three_body_dispersion(trimer.elements, trimer.positions, polarizabilities, trimer.molecule)
    done.append((index, polarization, dispersion))
    if len(done) % 10 == 0:
        print(f"{len(done)} of {len(wanted)}", flush=True)

index, polarization, dispersion = zip(*done)
OUT.parent.mkdir(parents=True, exist_ok=True)
np.savez(OUT, trimer_index=index, polarization=polarization, dispersion=dispersion)
print(f"finished {len(done)} of {len(wanted)}")
