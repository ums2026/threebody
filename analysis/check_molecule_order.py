"""Rerun MACE with the three molecules in all six orders. Reports numbers only.

Atoms are regrouped molecule by molecule, so both the atom order given to MACE
and which molecule is called A, B or C change. Nothing moves. The first row is
the energy saved by the main run, which used the file's own atom order.

Run from the project folder:
    python -m analysis.check_molecule_order 30870 30674
"""

import sys
from itertools import permutations

from analysis.mace_error import load_mace
from src.decompose import find_molecules, subsystems
from src.qaqua import load_qaqua
from src.run_qaqua_mace import LABELS, make_trimer, trimers_in
from src.runners.mace import MaceRunner
from src.threebody import three_body_energy

wanted = [int(a) for a in sys.argv[1:]]
if not set(wanted) <= set(trimers_in(("train", "validation"))):
    raise SystemExit("only train and validation trimers may be run")

saved, data, runner = load_mace(), load_qaqua(), MaceRunner("medium")
for index in wanted:
    trimer = make_trimer(data, index)
    molecules = find_molecules(trimer)
    print(f"\ntrimer {index}, {runner.version}, kcal/mol")
    print(f"  saved run     E3 {saved[index]:.12f}")
    values = []
    for order in permutations(range(3)):
        atoms = trimer[[a for m in order for a in molecules[m]]]
        pieces = subsystems(atoms)
        first = [int(pieces[x].arrays["file_atom"][0]) for x in "ABC"]
        assert first == [molecules[m][0] for m in order], "the order did not change"
        values.append(three_body_energy({x: runner.energy(pieces[x]) for x in LABELS}))
        print(f"  order {order}  E3 {values[-1]:.12f}")
    print(f"  largest change among the six orders   {max(values) - min(values):.3e}")
    print(f"  largest change from the saved run     "
          f"{max(abs(v - saved[index]) for v in values):.3e}")
