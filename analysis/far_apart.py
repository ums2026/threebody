"""E3 of trimer 23a after moving one molecule far away. Numbers only, no pass mark.

No reference energies are opened, and E3 of the real trimer is not printed.
Also prints the charge MACE-POLAR-1 puts on the moved molecule, which should be 0.

Run from the project folder, on a compute node:
    .venv-polar/bin/python -W ignore -m analysis.far_apart MACE-POLAR-1_medium 100
"""

import sys

from src.decompose import find_molecules, subsystems
from src.run_3b69_mace import LABELS, geometry_files, make_runner, read_trimer
from src.threebody import three_body_energy
model, d = sys.argv[1], float(sys.argv[2])
r = make_runner(model); t = read_trimer(geometry_files()["23a"]); mol = find_molecules(t)
for name, m in zip("ABC", mol):
    x = t.copy(); x.positions[m] += [d, 0, 0]
    p = subsystems(x); e = {l: r.energy(p[l]) for l in LABELS}
    other = "".join(c for c in "ABC" if c != name)
    line = f"{model} {name} moved {d:6.0f} A: E3 {three_body_energy(e):+.2e}  E(ABC)-E({other})-E({name}) {e['ABC']-e[other]-e[name]:+.2e}"
    if "POLAR" in model:
        r.energy(x); q = r.calculator.results["charges"]; s = r.calculator.results["spins"]
        line += f"  charge on moved molecule {q[m].sum():+.2e}"
    print(line)
