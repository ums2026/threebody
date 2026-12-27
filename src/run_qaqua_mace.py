"""Save MACE energies and descriptors for the seven pieces of q-AQUA trimers.

Reads geometries and the split only. Reference energies are never used here.

Run from the project folder, for example:
    python -m src.run_qaqua_mace --model small --sample 100 --out results/timing
    python -m src.run_qaqua_mace --model small --chunk 0 --out results/qaqua_mace
    python -m src.run_qaqua_mace --count-chunks

Each output file is a .npz holding:
    trimer_index   (n,)         line number of the trimer in qaqua_split.csv, from 0
    piece_labels   (7,)         A, B, C, AB, AC, BC, ABC
    energies       (n, 7)       kcal/mol, columns in piece_labels order
    descriptors    (n, 36, F)   one row per atom of each piece, pieces end to end
    row_piece      (36,)        which piece each descriptor row belongs to
    row_atom       (36,)        which atom (0-8, file order) each row describes
    code_version   ()           git commit of the code; "-dirty" means edited since

Chunks are cut from a fixed random order (seed 0) of all the chosen trimers, so
any set of finished chunks is a random mix. This does not change the split.
"""

import argparse
import csv
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from ase import Atoms

from src.decompose import subsystems
from src.qaqua import load_qaqua

SPLIT = Path("data/splits/qaqua_split.csv")
LABELS = ("A", "B", "C", "AB", "AC", "BC", "ABC")
ORDER_SEED = 0  # order in which trimers are run, nothing else
ALLOWED_SETS = ("train", "validation", "test", "far")


def trimers_in(sets):
    """Return the trimer indices in the given sets, in file order."""
    with SPLIT.open() as handle:
        return [int(row["index"]) for row in csv.DictReader(handle) if row["set"] in sets]


def run_order(indices):
    """Return the indices in a fixed random order."""
    return [int(i) for i in np.random.default_rng(ORDER_SEED).permutation(indices)]


def code_version():
    """Return the git commit of the code being run."""
    command = ["git", "describe", "--always", "--dirty", "--abbrev=12"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


def evenly_spaced(indices, count):
    """Return count indices spread evenly over the list."""
    places = np.linspace(0, len(indices) - 1, count).round().astype(int)
    return [indices[p] for p in places]


def make_trimer(data, index):
    """Build one trimer whose atoms remember their number in the file."""
    trimer = Atoms(list(data.elements), positions=data.positions[index])
    trimer.new_array("file_atom", np.arange(len(trimer)))
    return trimer


def run(runner, data, indices):
    """Return the arrays to save for these trimers."""
    energies, descriptors, layout = [], [], None
    for index in indices:
        pieces = subsystems(make_trimer(data, index))
        energies.append([runner.energy(pieces[label]) for label in LABELS])
        descriptors.append(np.vstack([runner.descriptors(pieces[label]) for label in LABELS]))

        row_piece = [label for label in LABELS for _ in pieces[label]]
        row_atom = [int(a) for label in LABELS for a in pieces[label].arrays["file_atom"]]
        if layout is None:
            layout = (row_piece, row_atom)
        elif layout != (row_piece, row_atom):
            raise ValueError(f"trimer {index}: atoms are in a different order")

    return {
        "trimer_index": np.array(indices),
        "piece_labels": np.array(LABELS),
        "energies": np.array(energies),
        "descriptors": np.array(descriptors),
        "row_piece": np.array(layout[0]),
        "row_atom": np.array(layout[1]),
        "energy_units": np.array("kcal/mol"),
        "model_version": np.array(runner.version),
    }


def save(path, arrays):
    """Write under a temporary name, then rename: a killed job leaves no half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.stem}.tmp{os.getpid()}.npz")
    np.savez(temporary, **arrays)
    os.replace(temporary, path)


def already_done(path, indices):
    """True if path exists and holds exactly these trimers."""
    if not path.exists():
        return False
    with np.load(path) as saved:
        if not np.array_equal(saved["trimer_index"], indices):
            raise SystemExit(f"{path} holds different trimers. Use a new --out folder.")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=("small", "medium"), default="small")
    parser.add_argument("--sets", nargs="+", choices=ALLOWED_SETS, default=["train"])
    parser.add_argument("--out", type=Path, default=Path("results/qaqua_mace"))
    parser.add_argument("--chunk-size", type=int, default=500)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--chunk", type=int, help="run chunk number N, from 0")
    what.add_argument("--sample", type=int, help="run N evenly spaced trimers")
    what.add_argument("--count-chunks", action="store_true")
    args = parser.parse_args()

    indices = trimers_in(args.sets)
    n_chunks = -(-len(indices) // args.chunk_size)
    if args.count_chunks:
        print(f"{len(indices)} trimers in {args.sets}: chunks 0-{n_chunks - 1}")
        return

    if args.sample is not None:
        indices = evenly_spaced(indices, args.sample)
        name = f"sample_{args.sample}.npz"
    else:
        if not 0 <= args.chunk < n_chunks:
            raise SystemExit(f"chunk must be 0-{n_chunks - 1}")
        first = args.chunk * args.chunk_size
        indices = run_order(indices)[first : first + args.chunk_size]
        name = f"chunk_{args.chunk:04d}.npz"

    path = args.out / args.model / "-".join(args.sets) / name
    if already_done(path, indices):
        print(f"{path} already finished, nothing to do")
        return

    from src.runners.mace import MaceRunner  # slow import, so only when needed

    version = code_version()
    start = time.perf_counter()
    data = load_qaqua()
    runner = MaceRunner(args.model)
    run(runner, data, indices[:1])  # warm-up: the first call also compiles
    ready = time.perf_counter()
    arrays = run(runner, data, indices)
    finished = time.perf_counter()
    arrays["code_version"] = np.array(version)
    save(path, arrays)

    n = len(indices)
    print(f"host {os.uname().nodename}  model {runner.version}  code {version}")
    print(f"startup {ready - start:.1f} s")
    print(f"{n} trimers in {finished - ready:.1f} s = {(finished - ready) / n:.4f} s each")
    print(f"descriptors {arrays['descriptors'].shape} {arrays['descriptors'].dtype}")
    print(f"{path}: {path.stat().st_size} bytes = {path.stat().st_size / n:.0f} per trimer")


if __name__ == "__main__":
    main()
