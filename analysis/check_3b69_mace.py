"""Checks on the saved 3B-69 MACE run. Reports numbers only, with no pass mark.

No reference energies are opened. Three-body energies are not printed, only how
much they change, so a prediction can still be made before seeing any results.

Run from the project folder, on a compute node (slurm/3b69_mace.sbatch):
    python -m analysis.check_3b69_mace file        the saved file: counts, NaN, labels
    python -m analysis.check_3b69_mace 03b         rotation and six orders, one trimer
Both check the first medium run. Add a model name to check another one, for example:
    python -m analysis.check_3b69_mace file MACE-OFF23_small
"""

import sys
from itertools import permutations

import numpy as np
from scipy.spatial.transform import Rotation

from src.decompose import find_molecules, subsystems
from src.run_3b69_mace import OUT, geometry_files, make_runner, output_file, read_trimer
from src.run_qaqua_mace import LABELS
from src.threebody import three_body_energy


def check_file(saved, path):
    files = geometry_files()
    ids = saved["trimer_id"].tolist()
    print(f"{path}\n  {saved['model_version']}, {saved['energy_units']}, commit {saved['commit']}")
    print(f"  script {saved['script_blob']}, tracked files edited: {saved['uncommitted_changes']}")
    print(f"  trimers {len(ids)}, distinct {len(set(ids))}, crystals {len(set(saved['crystal']))}, "
          f"same ids as the geometry folder: {ids == list(files)}")
    for name in ("energies", "descriptors"):
        values = saved[name]
        print(f"  {name} {values.shape} {values.dtype}: NaN {np.isnan(values).sum()}, "
              f"infinite {np.isinf(values).sum()}")

    # Work out every row label again from the geometry, and compare.
    trimer, piece, atom, element = [], [], [], []
    for trimer_id, path in files.items():
        atoms = read_trimer(path)
        a, b, c = find_molecules(atoms)
        members = {"A": a, "B": b, "C": c, "AB": a + b, "AC": a + c, "BC": b + c, "ABC": a + b + c}
        for label in LABELS:
            for i in members[label]:
                trimer.append(trimer_id)
                piece.append(label)
                atom.append(i)
                element.append(atoms.symbols[i])
    for name, expected in (("row_trimer", trimer), ("row_piece", piece),
                           ("row_atom", atom), ("row_element", element)):
        print(f"  {name} agrees with the geometry files: {saved[name].tolist() == expected}")


def check_trimer(saved, trimer_id, runner):
    trimer = read_trimer(geometry_files()[trimer_id])
    place = saved["trimer_id"].tolist().index(trimer_id)
    old = dict(zip(LABELS, saved["energies"][place].tolist()))
    rows = (saved["row_trimer"] == trimer_id) & (saved["row_piece"] == "ABC")
    old_descriptors = saved["descriptors"][rows][np.argsort(saved["row_atom"][rows])]

    def compare(atoms):
        """Change from the saved run: in E3, in E(ABC), and largest in a descriptor."""
        pieces = subsystems(atoms)
        new = {label: runner.energy(pieces[label]) for label in LABELS}
        descriptors = runner.descriptors(pieces["ABC"])
        descriptors = descriptors[np.argsort(pieces["ABC"].arrays["file_atom"])]
        return (abs(three_body_energy(new) - three_body_energy(old)),
                abs(new["ABC"] - old["ABC"]), np.abs(descriptors - old_descriptors).max())

    def show(name, atoms):
        print(f"  {name:28s}" + "".join(f"{x:14.2e}" for x in compare(atoms)))

    print(f"\ntrimer {trimer_id}, {trimer.get_chemical_formula()}, {runner.version}, kcal/mol")
    print(f"  one float64 rounding step near E(ABC) is {np.spacing(abs(old['ABC'])):.1e}")
    print(f"  {'change from the saved run':28s}{'E3':>14s}{'E(ABC)':>14s}{'descriptor':>14s}")
    show("same geometry again", trimer)

    rotated = trimer.copy()
    rotated.positions = trimer.positions @ Rotation.random(rng=np.random.default_rng(0)).as_matrix().T
    show("random rotation", rotated)

    molecules = find_molecules(trimer)
    for order in permutations(range(3)):
        atoms = trimer[[i for m in order for i in molecules[m]]]
        pieces = subsystems(atoms)
        first = [int(pieces[x].arrays["file_atom"][0]) for x in "ABC"]
        assert first == [molecules[m][0] for m in order], "the order did not change"
        show("order " + " ".join("ABC"[m] for m in order), atoms)

    # Control: this must be far bigger, or the checks above could not see a problem.
    nudged = trimer.copy()
    nudged.positions[0, 0] += 0.01
    show("control: atom 0 + 0.01 A", nudged)


if __name__ == "__main__":
    model = sys.argv[2] if len(sys.argv) > 2 else None
    saved_file = output_file(model) if model else OUT
    with np.load(saved_file) as archive:
        contents = {name: archive[name] for name in archive.files}
    if sys.argv[1] == "file":
        check_file(contents, saved_file)
    else:
        if model:
            runner = make_runner(model)
        else:
            from src.runners.mace import MaceRunner

            runner = MaceRunner("medium")
        check_trimer(contents, sys.argv[1], runner)
