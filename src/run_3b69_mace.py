"""Save MACE energies and descriptors for the seven pieces of the 3B-69 trimers.

Reads geometries only. Reference energies are never opened here. Uses the same
runner, decomposition and units as src/run_qaqua_mace.py.

Run from the project folder, on a compute node (slurm/3b69_mace.sbatch):
    python -m src.run_3b69_mace --workers 8

Trimers have different numbers of atoms, so descriptor rows for all trimers are
stacked in one long table, and three label columns say what each row is.
results/3b69_mace/medium/all_trimers.npz holds:
    trimer_id      (69,)      01a ... 23c
    crystal        (69,)      01 ... 23
    file_name      (69,)      geometry file
    n_atoms        (69,)      atoms in the whole trimer
    piece_labels   (7,)       A, B, C, AB, AC, BC, ABC
    energies       (69, 7)    kcal/mol, columns in piece_labels order
    descriptors    (rows, F)  one row per atom of each piece of each trimer
    row_trimer     (rows,)    trimer_id of the row
    row_piece      (rows,)    piece of the row
    row_atom       (rows,)    atom number in the geometry file, from 0
    row_element    (rows,)    chemical symbol of that atom
    energy_units, model_version, commit, uncommitted_changes, script_blob
script_blob is git's fingerprint of this file as it ran. If this file is
committed later, `git rev-parse COMMIT:src/run_3b69_mace.py` should match it.
"""

import argparse
import multiprocessing
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from ase import Atoms

from src.decompose import subsystems
from src.run_qaqua_mace import LABELS, save

GEOMETRIES = Path("data/3b69/geometries")
OUT = Path("results/3b69_mace/medium/all_trimers.npz")
MODEL = "medium"

runner = None  # one per worker process, made by start_worker


def geometry_files():
    """Return {trimer id: path} for all trimers, sorted by id."""
    files = {path.name[:3]: path for path in sorted(GEOMETRIES.glob("*.xyz"))}
    if len(files) != 69:
        raise ValueError(f"expected 69 trimers, found {len(files)}")
    return files


def read_trimer(path):
    """Read one xyz file. Line 2, the comment, is skipped in case it has an energy."""
    lines = path.read_text().splitlines()
    rows = [line.split() for line in lines[2 : 2 + int(lines[0])]]
    trimer = Atoms([r[0] for r in rows], positions=[[float(x) for x in r[1:4]] for r in rows])
    trimer.new_array("file_atom", np.arange(len(trimer)))
    return trimer


def git(*args):
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def start_worker():
    global runner
    from src.runners.mace import MaceRunner  # slow import, so only in workers

    runner = MaceRunner(MODEL)


def run_one(item):
    """Return everything to save for one trimer."""
    trimer_id, path = item
    trimer = read_trimer(path)
    pieces = subsystems(trimer)
    return {
        "trimer_id": trimer_id,
        "n_atoms": len(trimer),
        "energies": [runner.energy(pieces[label]) for label in LABELS],
        "descriptors": np.vstack([runner.descriptors(pieces[label]) for label in LABELS]),
        "row_piece": [label for label in LABELS for _ in pieces[label]],
        "row_atom": [int(a) for label in LABELS for a in pieces[label].arrays["file_atom"]],
        "row_element": [s for label in LABELS for s in pieces[label].symbols],
        "version": runner.version,
    }


def combine(results, files):
    """Stack the per-trimer results into the arrays described at the top."""
    return {
        "trimer_id": np.array([r["trimer_id"] for r in results]),
        "crystal": np.array([r["trimer_id"][:2] for r in results]),
        "file_name": np.array([files[r["trimer_id"]].name for r in results]),
        "n_atoms": np.array([r["n_atoms"] for r in results]),
        "piece_labels": np.array(LABELS),
        "energies": np.array([r["energies"] for r in results]),
        "descriptors": np.vstack([r["descriptors"] for r in results]),
        "row_trimer": np.array([r["trimer_id"] for r in results for _ in r["row_piece"]]),
        "row_piece": np.array([x for r in results for x in r["row_piece"]]),
        "row_atom": np.array([x for r in results for x in r["row_atom"]]),
        "row_element": np.array([x for r in results for x in r["row_element"]]),
        "energy_units": np.array("kcal/mol"),
        "model_version": np.array(results[0]["version"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=1, help="trimers run at once")
    args = parser.parse_args()
    if OUT.exists():
        raise SystemExit(f"{OUT} already exists. Nothing was changed.")

    # Recorded before the run, so it describes the code that is about to run.
    provenance = {
        "commit": np.array(git("rev-parse", "HEAD")),
        "uncommitted_changes": np.array(bool(git("status", "--porcelain", "--untracked-files=no"))),
        "script_blob": np.array(git("hash-object", "src/run_3b69_mace.py")),
    }
    start = time.perf_counter()
    files = geometry_files()
    # "spawn" starts clean processes. Each worker loads its own copy of the model.
    with multiprocessing.get_context("spawn").Pool(args.workers, start_worker) as pool:
        results = pool.map(run_one, files.items(), chunksize=1)  # keeps the order
    arrays = combine(results, files) | provenance
    save(OUT, arrays)

    print(f"host {os.uname().nodename}  model {arrays['model_version']}  commit {arrays['commit']}")
    print(f"{len(results)} trimers in {time.perf_counter() - start:.0f} s with {args.workers} workers")
    print(f"descriptors {arrays['descriptors'].shape} {arrays['descriptors'].dtype}")
    print(f"{OUT}: {OUT.stat().st_size} bytes")


if __name__ == "__main__":
    main()
