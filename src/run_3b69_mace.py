"""Save MACE energies and descriptors for the seven pieces of the 3B-69 trimers.

Reads geometries only. Reference energies are never opened here. Uses the same
runner, decomposition and units as src/run_qaqua_mace.py.

Run from the project folder, on a compute node (slurm/3b69_mace.sbatch):
    python -m src.run_3b69_mace --model MACE-OFF23_small --test
    python -m src.run_3b69_mace --model MACE-OFF23_small --workers 8

--test runs one of the largest trimers twice, loading the model again each time,
and saves nothing. It prints no energies, only whether the two runs agree.

Trimers have different numbers of atoms, so descriptor rows for all trimers are
stacked in one long table, and three label columns say what each row is.
results/3b69_mace/<model name>/all_trimers.npz (for MACE-POLAR-1,
results/3b69_polar/medium/all_trimers.npz) holds:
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
    model_sha256, mace_version (not in the first medium run, which is in medium/)
run_info.json, next to it, repeats the single-value entries as plain text.
script_blob is git's fingerprint of this file as it ran. If this file is
committed later, `git rev-parse COMMIT:src/run_3b69_mace.py` should match it.
"""

import argparse
import json
import multiprocessing
import os
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
from ase import Atoms

from src.decompose import find_molecules, subsystems
from src.run_qaqua_mace import LABELS, save
from src.threebody import three_body_energy

GEOMETRIES = Path("data/3b69/geometries")
RESULTS = Path("results/3b69_mace")
OUT = RESULTS / "medium" / "all_trimers.npz"  # the first run, used by analysis/
# Model name -> the checkpoint name MaceRunner knows it by.
MODELS = {
    "MACE-OFF23_small": "small",
    "MACE-OFF23_large": "large",
    "MACE-OFF24_medium": "off24_medium",
}
# MACE-POLAR-1 has its own runner, environment (.venv-polar) and results folder.
POLAR_MODELS = {"MACE-POLAR-1_medium": "medium"}
POLAR_RESULTS = Path("results/3b69_polar")
TEST_TRIMER = "23a"  # 39 atoms, the most in 3B-69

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


def output_file(model):
    if model in POLAR_MODELS:
        return POLAR_RESULTS / POLAR_MODELS[model] / "all_trimers.npz"
    return RESULTS / model / "all_trimers.npz"


def make_runner(model):
    """Load a model by its name in MODELS or POLAR_MODELS."""
    if model in POLAR_MODELS:  # slow imports, so only when needed
        from src.runners.mace_polar import MacePolarRunner

        return MacePolarRunner(POLAR_MODELS[model])
    from src.runners.mace import MaceRunner

    return MaceRunner(MODELS[model])


def start_worker(model):
    global runner
    runner = make_runner(model)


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
        "model_sha256": runner.model_sha256,
        "mace_version": runner.mace_version,
    }


def only_value(results, key):
    """Return the value all trimers share. Stop if workers loaded different models."""
    values = {r[key] for r in results}
    if len(values) != 1:
        raise ValueError(f"{key} differs between trimers: {sorted(values)}")
    return np.array(values.pop())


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
        "model_version": only_value(results, "version"),
        "model_sha256": only_value(results, "model_sha256"),
        "mace_version": only_value(results, "mace_version"),
    }


def test_far(trimer):
    """Move one molecule 100 A away and print E3, which should be close to zero.

    Reports numbers only, with no pass mark. E3 of the real trimer is not printed.
    """
    molecules = find_molecules(trimer)
    for name, molecule in zip("ABC", molecules):
        moved = trimer.copy()
        moved.positions[molecule] += [100.0, 0.0, 0.0]
        pieces = subsystems(moved)
        energies = {label: runner.energy(pieces[label]) for label in LABELS}
        print(f"  {name} moved 100 A: E3 {three_body_energy(energies):.1e} kcal/mol, one "
              f"rounding step near E(ABC) is {np.spacing(abs(energies['ABC'])):.1e}")
    for label, piece in subsystems(trimer).items():
        charge, spin = runner.total_charge_and_spin(piece)
        print(f"  {label:3s} sum of atomic charges {charge:.1e}, of atomic spins {spin:.1e}")


def test_one(model):
    """Run one trimer twice with a freshly loaded model. Saves nothing."""
    item = (TEST_TRIMER, geometry_files()[TEST_TRIMER])
    runs = []
    for _ in range(2):
        start_worker(model)
        start = time.perf_counter()
        runs.append(run_one(item))
        seconds = time.perf_counter() - start
    print(f"TEST {runs[0]['version']}  trimer {TEST_TRIMER}, {runs[0]['n_atoms']} atoms")
    print(f"  sha256 {runs[0]['model_sha256']}  mace {runs[0]['mace_version']}")
    passed = True
    for name in ("energies", "descriptors"):
        first, second = (np.asarray(r[name]) for r in runs)
        finite = bool(np.isfinite(first).all() and np.isfinite(second).all())
        same = np.array_equal(first, second)
        passed = passed and finite and same and first.dtype == np.float64
        print(f"  {name} {first.shape} {first.dtype}: no NaN or infinity {finite}, "
              f"identical {same}, largest difference {np.abs(first - second).max():.1e}")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    print(f"  second run {seconds:.1f} s, peak memory {peak:.2f} GB")
    if model in POLAR_MODELS:
        test_far(read_trimer(item[1]))
    if not passed:
        raise SystemExit("TEST FAILED")
    print("TEST PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=[*MODELS, *POLAR_MODELS], required=True)
    parser.add_argument("--test", action="store_true", help="one trimer, twice, save nothing")
    parser.add_argument("--workers", type=int, default=1, help="trimers run at once")
    args = parser.parse_args()
    if args.test:
        test_one(args.model)
        return
    out = output_file(args.model)
    if out.exists():
        raise SystemExit(f"{out} already exists. Nothing was changed.")

    # Recorded before the run, so it describes the code that is about to run.
    provenance = {
        "commit": np.array(git("rev-parse", "HEAD")),
        "uncommitted_changes": np.array(bool(git("status", "--porcelain", "--untracked-files=no"))),
        "script_blob": np.array(git("hash-object", "src/run_3b69_mace.py")),
    }
    start = time.perf_counter()
    files = geometry_files()
    # "spawn" starts clean processes. Each worker loads its own copy of the model.
    with multiprocessing.get_context("spawn").Pool(args.workers, start_worker, (args.model,)) as pool:
        results = pool.map(run_one, files.items(), chunksize=1)  # keeps the order
    arrays = combine(results, files) | provenance
    save(out, arrays)
    info = {name: value.item() for name, value in arrays.items() if value.ndim == 0}
    (out.parent / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")

    print(f"host {os.uname().nodename}  model {arrays['model_version']}  commit {arrays['commit']}")
    print(f"{len(results)} trimers in {time.perf_counter() - start:.0f} s with {args.workers} workers")
    print(f"descriptors {arrays['descriptors'].shape} {arrays['descriptors'].dtype}")
    print(f"{out}: {out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
