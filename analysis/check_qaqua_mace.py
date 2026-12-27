"""Two checks on the 100 sampled training trimers. Reports numbers only.

1. All seven energies of one trimer, to redo the three-body sum by hand.
2. The change in three-body energy when each trimer is randomly rotated.
   Control: moving one H by 0.01 A in 10 of them must change it, otherwise the
   check could not see a problem (for example a calculator returning old results).

Run from the project folder, after the matching --sample 100 run:
    python -m analysis.check_qaqua_mace small
"""

import sys

import numpy as np
from scipy.spatial.transform import Rotation

from src.decompose import subsystems
from src.qaqua import load_qaqua
from src.run_qaqua_mace import make_trimer
from src.runners.mace import MaceRunner
from src.threebody import three_body_energy

model = sys.argv[1]
saved = np.load(f"results/timing/{model}/train/sample_100.npz")
labels = [str(x) for x in saved["piece_labels"]]
rows = [dict(zip(labels, map(float, row))) for row in saved["energies"]]

print(f"{saved['model_version']}, trimer {saved['trimer_index'][0]}, kcal/mol")
for label in labels:
    print(f"  {label:4s}{rows[0][label]:20.8f}")
print(f"  E3  {three_body_energy(rows[0]):20.8f}")

data = load_qaqua()
runner = MaceRunner(model)
rng = np.random.default_rng(0)
changes, piece_changes, descriptor_changes, controls, moved = [], [], [], [], []


def all_energies(atoms):
    pieces = subsystems(atoms)
    return {label: runner.energy(pieces[label]) for label in labels}


for place, (index, row) in enumerate(zip(saved["trimer_index"], rows)):
    trimer = make_trimer(data, index)
    rotated = trimer.copy()
    rotated.positions = trimer.positions @ Rotation.random(rng=rng).as_matrix().T
    moved.append(np.abs(rotated.positions - trimer.positions).max())
    energies = all_energies(rotated)
    changes.append(abs(three_body_energy(energies) - three_body_energy(row)))
    piece_changes.append(max(abs(energies[label] - row[label]) for label in labels))

    if place % 10 == 0:
        whole = saved["row_piece"] == "ABC"
        order = saved["row_atom"][whole]
        new = runner.descriptors(subsystems(rotated)["ABC"])
        assert list(subsystems(rotated)["ABC"].arrays["file_atom"]) == list(order)
        descriptor_changes.append(np.abs(new - saved["descriptors"][place][whole]).max())
        nudged = trimer.copy()
        nudged.positions[0, 0] += 0.01
        controls.append(abs(three_body_energy(all_energies(nudged)) - three_body_energy(row)))

sizes = [abs(three_body_energy(r)) for r in rows]
print(f"{len(rows)} trimers, one random rotation each, kcal/mol")
print(f"  largest |change in E3|                {max(changes):.3e}")
print(f"  largest |change in any piece energy|  {max(piece_changes):.3e}")
print(f"  number of trimers with any change     {np.count_nonzero(piece_changes)}")
print(f"  smallest / median |E3|                {min(sizes):.3e} / {np.median(sizes):.3e}")
print(f"  spacing of float64 near E(ABC)        {np.spacing(abs(rows[0]['ABC'])):.3e}")
print(f"  smallest largest-atom-movement        {min(moved):.2f} A")
print(f"  descriptors, largest change (10)      {max(descriptor_changes):.3e}")
print("  control, |change in E3| for H + 0.01 A: " + " ".join(f"{c:.1e}" for c in controls))
