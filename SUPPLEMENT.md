# Supplement: code, jobs, environment, data and settings

Written 2026-12-27 from the files in this repository, `git log`, `sacct`, the
installed environment and file checksums, at commit `fb997c0`.
"unknown" means it could not be confirmed from those sources. "Inferred" means
it follows from timestamps and was not recorded by the run itself.

## 1. Scripts

Run every command from the project folder. The commit is the last one that
changed the file. "MACE model file" is the one in section 4.

### src/

| File | What it does | Command | Inputs | Outputs | Last commit |
|---|---|---|---|---|---|
| `src/__init__.py` | Empty package marker. | Not run directly (imported) | none | none | c793c54 (2026-12-25) |
| `src/decompose.py` | Finds the molecules in a trimer from bond distances and returns its seven pieces (A, B, C, AB, AC, BC, ABC). | Not run directly (imported) | an ASE `Atoms` object | dict of seven `Atoms` objects | e3e6bae (2026-12-26) |
| `src/network.py` | Defines `CorrectionNetwork`, a per-atom network whose outputs are summed with the three-body signs. | Not run directly (imported) | descriptors, signs, mean, std | one correction per trimer (kcal/mol) | f7c0cd3 (2026-12-27) |
| `src/overfit.py` | Trains the network on 10 training trimers for 2,001 steps as a check that it can fit them. | `.venv/bin/python -m src.overfit` | `results/qaqua_mace/medium/train-validation/chunk_*.npz`, `data/splits/qaqua_split.csv`, `data/qaqua/3b_data.xyz` | printed RMSE only; no file | 2d73b75 (2026-12-27) |
| `src/qaqua.py` | Loads the q-AQUA file, checks its format and converts hartree to kcal/mol. | Not run directly (imported) | `data/qaqua/3b_data.xyz` | positions, elements, energies in memory | 357c343 (2026-12-26) |
| `src/run_qaqua_mace.py` | Computes MACE energies and descriptors for the seven pieces of each trimer, one chunk or sample at a time. | `.venv/bin/python -m src.run_qaqua_mace --model medium --sets train validation --chunk-size 500 --chunk N --out results/qaqua_mace` (N = 0-69) | `data/qaqua/3b_data.xyz`, `data/splits/qaqua_split.csv`, MACE model file | `<out>/<model>/<sets>/chunk_NNNN.npz` or `sample_N.npz` | dd393c6 (2026-12-26) |
| `src/split_qaqua.py` | Filters the q-AQUA trimers by shape and assigns each to train, validation, test, far or excluded. | `.venv/bin/python -m src.split_qaqua` (stops if the split file already exists) | `data/qaqua/3b_data.xyz` | `data/splits/qaqua_split.csv` | 4e87f18 (2026-12-26) |
| `src/threebody.py` | Computes the three-body energy from the seven piece energies. | Not run directly (imported) | dict of seven energies | one energy, same units | 3dedb3e (2026-12-26) |
| `src/train.py` | Trains the correction network on the full training set and keeps the weights with the lowest validation RMSE. | `.venv/bin/python -u -m src.train HIDDEN LEARNING_RATE SEED`, e.g. `.venv/bin/python -u -m src.train 64 0.001 0` | `results/qaqua_mace/medium/train-validation/chunk_*.npz`, `data/splits/qaqua_split.csv`, `data/qaqua/3b_data.xyz` | `results/sweep/h<HIDDEN>_lr<RATE>_seed<SEED>/best.pt` and `log.csv` | fb997c0 (2026-12-27) |
| `src/training_data.py` | Loads the saved descriptors and energies for train or validation, and computes the descriptor mean and std. | Not run directly (imported) | `results/qaqua_mace/medium/train-validation/chunk_*.npz`, `data/splits/qaqua_split.csv`, `data/qaqua/3b_data.xyz` | `TrimerSet` tensors in memory | f9ef2d7 (2026-12-27) |
| `src/correction/__init__.py` | Empty package marker. | Not run directly (imported) | none | none | c793c54 (2026-12-25) |
| `src/runners/__init__.py` | Empty package marker. | Not run directly (imported) | none | none | c793c54 (2026-12-25) |
| `src/runners/base.py` | Defines the interface that model runners follow. | Not run directly (imported) | none | none | c793c54 (2026-12-25) |
| `src/runners/mace.py` | Wraps MACE-OFF23 in float64; converts eV to kcal/mol and returns descriptors. | Not run directly (imported) | ASE `Atoms`, MACE model file | energy (kcal/mol), descriptors | dd393c6 (2026-12-26) |

### analysis/

| File | What it does | Command | Inputs | Outputs | Last commit |
|---|---|---|---|---|---|
| `analysis/blind_trimers.py` | Counts trimers whose MACE three-body energy is below 1e-6 kcal/mol in size, for 10 training trimers and all validation trimers. | `.venv/bin/python -m analysis.blind_trimers` | `results/qaqua_mace/medium/train-validation/chunk_*.npz`, `data/splits/qaqua_split.csv`, `data/qaqua/3b_data.xyz` | printed only | 2d73b75 (2026-12-27) |
| `analysis/check_molecule_order.py` | Reruns MACE with the three molecules in all six orders and compares with the saved energy. | `.venv/bin/python -W ignore -m analysis.check_molecule_order 30870 30674` | trimer numbers, `results/qaqua_mace/medium/train-validation/chunk_*.npz`, `data/splits/qaqua_split.csv`, `data/qaqua/3b_data.xyz`, MACE medium model | printed only | 12f8302 (2026-12-27) |
| `analysis/check_qaqua_mace.py` | Prints the seven energies of one trimer and checks that rotating 100 sampled trimers does not change the energy. | `.venv/bin/python -m analysis.check_qaqua_mace small` (or `medium`) | `results/timing/<model>/train/sample_100.npz`, `data/qaqua/3b_data.xyz`, MACE model file | printed only | dd393c6 (2026-12-26) |
| `analysis/check_training_data.py` | Checks the training data loader and descriptor scaling on the full train and validation sets. | `srun --cpus-per-task=1 --mem=6G --time=00:15:00 .venv/bin/python -m analysis.check_training_data` | `results/qaqua_mace/medium/train-validation/chunk_*.npz`, `data/splits/qaqua_split.csv`, `data/qaqua/3b_data.xyz` | printed only | f9ef2d7 (2026-12-27) |
| `analysis/largest_errors.py` | Lists energies and distances for the 10 largest MACE errors in train and in validation. | `.venv/bin/python -m analysis.largest_errors` | `results/qaqua_mace/medium/train-validation/chunk_*.npz`, `data/splits/qaqua_split.csv`, `data/qaqua/3b_data.xyz` | printed only | 12f8302 (2026-12-27) |
| `analysis/mace_error.py` | Prints MACE error and baseline tables and plots validation. | `.venv/bin/python -m analysis.mace_error` | `results/qaqua_mace/medium/train-validation/chunk_*.npz`, `data/splits/qaqua_split.csv`, `data/qaqua/3b_data.xyz` | printed table, `figures/mace_vs_reference_validation.png` | 0130812 (2026-12-27) |
| `analysis/plot_qaqua_energies.py` | Plots a histogram of the q-AQUA reference three-body energies. | `.venv/bin/python -m analysis.plot_qaqua_energies` | `data/qaqua/3b_data.xyz` | printed summary, `figures/qaqua_energies.png` | 357c343 (2026-12-26) |
| `analysis/qaqua_geometry_report.py` | Reports molecule-finding failures, O-H bond windows and largest O-O distances. | `.venv/bin/python -m analysis.qaqua_geometry_report` | `data/qaqua/3b_data.xyz` | printed report, `figures/qaqua_max_oo.png` | 1a8dc4e (2026-12-27) |

### slurm/

| File | What it does | Command | Inputs | Outputs | Last commit |
|---|---|---|---|---|---|
| `slurm/qaqua_mace_array.sbatch` | Runs `src.run_qaqua_mace` on train and validation as 70 array tasks of up to 500 trimers. | `sbatch slurm/qaqua_mace_array.sbatch medium` | `data/qaqua/3b_data.xyz`, `data/splits/qaqua_split.csv`, MACE model file | `results/qaqua_mace/<model>/train-validation/chunk_*.npz`, `slurm/logs/qaqua-mace_*.out` | dd393c6 (2026-12-26) |
| `slurm/sweep.sbatch` | Runs `src.train` for three network sizes and three learning rates as nine array tasks. | `sbatch slurm/sweep.sbatch` | `results/qaqua_mace/medium/train-validation/chunk_*.npz`, `data/splits/qaqua_split.csv`, `data/qaqua/3b_data.xyz` | `results/sweep/h*/best.pt`, `results/sweep/h*/log.csv`, `results/sweep/<task>.log` | fb997c0 (2026-12-27) |
| `slurm/time_mace.sbatch` | Times MACE on 100 training trimers (`time`) or runs the checks on them (`check`), on one CPU type. | `sbatch slurm/time_mace.sbatch time small` or `sbatch slurm/time_mace.sbatch check small` (or `medium`) | `data/qaqua/3b_data.xyz`, `data/splits/qaqua_split.csv`, MACE model file; `check` also reads `results/timing/<model>/train/sample_100.npz` | `time`: `results/timing_6148/<model>/train/sample_100.npz`; both: `slurm/logs/time-mace_<job>.out` | dd393c6 (2026-12-26) |

### tests/

| File | What it does | Command | Inputs | Outputs | Last commit |
|---|---|---|---|---|---|
| `tests/test_invariance.py` | Placeholders for the far-apart, permutation, and translation and rotation tests; all three are skipped. | `.venv/bin/python -m pytest tests/test_invariance.py` | none | test result | c793c54 (2026-12-25) |
| `tests/test_network.py` | Checks that the network gives zero for far-apart molecules and not zero for close ones, using random descriptors. | `.venv/bin/python -m pytest tests/test_network.py` | none (random, seed 0) | test result | f7c0cd3 (2026-12-27) |
| `tests/test_pairwise_zero.py` | Checks that a pairs-only energy gives zero three-body energy for all 69 trimers, and that an added 0.5 is recovered. | `.venv/bin/python -m pytest tests/test_pairwise_zero.py` | `data/3b69/geometries/*.xyz` | test result | b3d460d (2026-12-26) |
| `tests/test_regression.py` | Placeholder for the frozen reference test; skipped. | `.venv/bin/python -m pytest tests/test_regression.py` | none | test result | c793c54 (2026-12-25) |

Notes:

- `check_qaqua_mace.py` reads `results/timing/`, but `time_mace.sbatch time` now
  writes to `results/timing_6148/`. To make the file it reads:
  `.venv/bin/python -m src.run_qaqua_mace --model small --sample 100 --out results/timing`
  (or `--model medium`).
- `sweep.sbatch` writes its logs in `results/sweep/`, so that folder must exist
  before the job is submitted.
- `train.py` changed after the first training run. See section 5.
- The table describes `train.py` at `fb997c0`. It was changed later on 2026-12-27
  to also write `settings.json` (settings, git commit, uncommitted changes, start
  time, Slurm job) and to stop if the output folder holds a finished run. The
  network, loss and training steps did not change. The ten runs in section 5 came
  before this, so they have no `settings.json`.

## 2. Slurm jobs

From `sacct`, all jobs it holds for this user: 93 entries, counting each array
task as one (91 completed, 2 not). Times are cluster local time (Pacific). Two
later check jobs are not in the table: 2262144 (split rerun, section 5) and
2262156 (short test of the changed `train.py`, stopped on purpose).

| Job | Script | Submitted | Started | Ended | Run time | Final state | Exit code | Node |
|---|---|---|---|---|---|---|---|---|
| 2248371 | `slurm/time_mace.sbatch medium` (a) | 2026-12-26 20:07:28 | 2026-12-26 20:07:37 | 2026-12-26 20:10:52 | 00:03:15 | COMPLETED | 0:0 | oat-04 |
| 2248372 | `slurm/time_mace.sbatch small` (a) | 2026-12-26 20:07:28 | 2026-12-26 20:08:07 | 2026-12-26 20:10:50 | 00:02:43 | COMPLETED | 0:0 | wheat-07 |
| 2248382 | `slurm/time_mace.sbatch check medium` (a) | 2026-12-26 20:11:49 | 2026-12-26 20:18:16 | 2026-12-26 20:20:11 | 00:01:55 | COMPLETED | 0:0 | wheat-08 |
| 2248383 | `slurm/time_mace.sbatch time small` (a) | 2026-12-26 20:11:49 | 2026-12-26 20:21:49 | 2026-12-26 20:23:09 | 00:01:20 | COMPLETED | 0:0 | wheat-04 |
| 2248384 | `slurm/time_mace.sbatch time medium` (a) | 2026-12-26 20:11:49 | 2026-12-26 20:22:19 | 2026-12-26 20:25:06 | 00:02:47 | COMPLETED | 0:0 | wheat-08 |
| 2248385 | `slurm/time_mace.sbatch check small` (a) | 2026-12-26 20:11:50 | 2026-12-26 20:25:22 | 2026-12-26 20:26:11 | 00:00:49 | COMPLETED | 0:0 | wheat-08 |
| 2248438 | `/tmp/resume_usthanu.sh` (contents unknown) | 2026-12-26 20:22:05 | 2026-12-26 20:22:50 | 2026-12-26 20:22:58 | 00:00:08 | FAILED | 127:0 | rye-01 |
| 2248445 | inline shell: `src.run_qaqua_mace`, small, resume test (b) | 2026-12-26 20:23:04 | 2026-12-26 20:23:20 | 2026-12-26 20:23:59 | 00:00:39 | FAILED | 1:0 | rye-02 |
| 2248502 | inline shell: `src.run_qaqua_mace`, medium, chunk 0 of size 5, to `results/order_test` (b) | 2026-12-26 20:30:28 | 2026-12-26 20:30:56 | 2026-12-26 20:31:21 | 00:00:25 | COMPLETED | 0:0 | wheat-08 |
| 2248514_0 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 21:21:48 | 2026-12-26 21:33:01 | 00:11:13 | COMPLETED | 0:0 | rye-01 |
| 2248514_1 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 21:23:19 | 2026-12-26 21:34:23 | 00:11:04 | COMPLETED | 0:0 | rye-02 |
| 2248514_2 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 21:23:19 | 2026-12-26 21:33:52 | 00:10:33 | COMPLETED | 0:0 | rye-02 |
| 2248514_3 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 21:27:22 | 2026-12-26 21:38:26 | 00:11:04 | COMPLETED | 0:0 | rye-02 |
| 2248514_4 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 21:27:22 | 2026-12-26 21:37:20 | 00:09:58 | COMPLETED | 0:0 | rye-01 |
| 2248514_5 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 21:27:52 | 2026-12-26 21:38:59 | 00:11:07 | COMPLETED | 0:0 | rye-02 |
| 2248514_6 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 21:30:57 | 2026-12-26 21:41:11 | 00:10:14 | COMPLETED | 0:0 | rye-01 |
| 2248514_7 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 21:38:33 | 2026-12-26 21:49:17 | 00:10:44 | COMPLETED | 0:0 | rye-02 |
| 2248514_8 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 21:39:04 | 2026-12-26 21:49:57 | 00:10:53 | COMPLETED | 0:0 | rye-02 |
| 2248514_9 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 21:39:34 | 2026-12-26 21:49:52 | 00:10:18 | COMPLETED | 0:0 | rye-01 |
| 2248514_10 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 21:40:05 | 2026-12-26 21:51:04 | 00:10:59 | COMPLETED | 0:0 | rye-01 |
| 2248514_11 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 21:40:05 | 2026-12-26 21:49:53 | 00:09:48 | COMPLETED | 0:0 | rye-01 |
| 2248514_12 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 21:41:36 | 2026-12-26 21:52:30 | 00:10:54 | COMPLETED | 0:0 | rye-01 |
| 2248514_13 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 21:50:14 | 2026-12-26 22:01:34 | 00:11:20 | COMPLETED | 0:0 | rye-01 |
| 2248514_14 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 21:50:45 | 2026-12-26 22:01:22 | 00:10:37 | COMPLETED | 0:0 | rye-01 |
| 2248514_15 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:00:24 | 2026-12-26 22:12:54 | 00:12:30 | COMPLETED | 0:0 | wheat-02 |
| 2248514_16 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:04:26 | 2026-12-26 22:12:22 | 00:07:56 | COMPLETED | 0:0 | barley-04 |
| 2248514_17 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:04:26 | 2026-12-26 22:12:11 | 00:07:45 | COMPLETED | 0:0 | barley-04 |
| 2248514_18 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:05:28 | 2026-12-26 22:17:27 | 00:11:59 | COMPLETED | 0:0 | wheat-04 |
| 2248514_19 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:05:58 | 2026-12-26 22:13:29 | 00:07:31 | COMPLETED | 0:0 | barley-04 |
| 2248514_20 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:05:58 | 2026-12-26 22:13:35 | 00:07:37 | COMPLETED | 0:0 | barley-04 |
| 2248514_21 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:05:58 | 2026-12-26 22:13:24 | 00:07:26 | COMPLETED | 0:0 | barley-04 |
| 2248514_22 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:05:58 | 2026-12-26 22:13:27 | 00:07:29 | COMPLETED | 0:0 | barley-04 |
| 2248514_23 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:12:35 | 2026-12-26 22:20:12 | 00:07:37 | COMPLETED | 0:0 | barley-01 |
| 2248514_24 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:12:35 | 2026-12-26 22:20:20 | 00:07:45 | COMPLETED | 0:0 | barley-04 |
| 2248514_25 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:13:05 | 2026-12-26 22:24:58 | 00:11:53 | COMPLETED | 0:0 | wheat-02 |
| 2248514_26 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:13:36 | 2026-12-26 22:20:59 | 00:07:23 | COMPLETED | 0:0 | barley-04 |
| 2248514_27 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:13:36 | 2026-12-26 22:21:03 | 00:07:27 | COMPLETED | 0:0 | barley-04 |
| 2248514_28 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:13:36 | 2026-12-26 22:21:12 | 00:07:36 | COMPLETED | 0:0 | barley-04 |
| 2248514_29 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:13:36 | 2026-12-26 22:21:00 | 00:07:24 | COMPLETED | 0:0 | barley-04 |
| 2248514_30 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:17:39 | 2026-12-26 22:25:29 | 00:07:50 | COMPLETED | 0:0 | barley-04 |
| 2248514_31 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:20:17 | 2026-12-26 22:27:56 | 00:07:39 | COMPLETED | 0:0 | barley-04 |
| 2248514_32 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:21:17 | 2026-12-26 22:28:58 | 00:07:41 | COMPLETED | 0:0 | barley-04 |
| 2248514_33 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:21:17 | 2026-12-26 22:28:59 | 00:07:42 | COMPLETED | 0:0 | barley-04 |
| 2248514_34 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:21:17 | 2026-12-26 22:28:37 | 00:07:20 | COMPLETED | 0:0 | barley-04 |
| 2248514_35 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:22:18 | 2026-12-26 22:29:56 | 00:07:38 | COMPLETED | 0:0 | barley-04 |
| 2248514_36 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:22:18 | 2026-12-26 22:29:53 | 00:07:35 | COMPLETED | 0:0 | barley-04 |
| 2248514_37 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:25:21 | 2026-12-26 22:33:06 | 00:07:45 | COMPLETED | 0:0 | barley-04 |
| 2248514_38 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:25:51 | 2026-12-26 22:37:47 | 00:11:56 | COMPLETED | 0:0 | wheat-05 |
| 2248514_39 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:28:26 | 2026-12-26 22:35:59 | 00:07:33 | COMPLETED | 0:0 | barley-04 |
| 2248514_40 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:28:56 | 2026-12-26 22:36:22 | 00:07:26 | COMPLETED | 0:0 | barley-04 |
| 2248514_41 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:29:57 | 2026-12-26 22:44:38 | 00:14:41 | COMPLETED | 0:0 | rye-02 |
| 2248514_42 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:31:06 | 2026-12-26 22:45:47 | 00:14:41 | COMPLETED | 0:0 | rye-02 |
| 2248514_43 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:46:00 | 2026-12-26 22:54:00 | 00:08:00 | COMPLETED | 0:0 | barley-02 |
| 2248514_44 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:46:00 | 2026-12-26 22:53:39 | 00:07:39 | COMPLETED | 0:0 | barley-02 |
| 2248514_45 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:46:31 | 2026-12-26 22:54:18 | 00:07:47 | COMPLETED | 0:0 | barley-02 |
| 2248514_46 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 22:47:02 | 2026-12-26 22:54:40 | 00:07:38 | COMPLETED | 0:0 | barley-02 |
| 2248514_47 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:05:40 | 2026-12-26 23:13:15 | 00:07:35 | COMPLETED | 0:0 | barley-03 |
| 2248514_48 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:05:40 | 2026-12-26 23:13:12 | 00:07:32 | COMPLETED | 0:0 | barley-03 |
| 2248514_49 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:06:41 | 2026-12-26 23:13:54 | 00:07:13 | COMPLETED | 0:0 | barley-03 |
| 2248514_50 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:08:34 | 2026-12-26 23:16:02 | 00:07:28 | COMPLETED | 0:0 | barley-03 |
| 2248514_51 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:08:34 | 2026-12-26 23:16:15 | 00:07:41 | COMPLETED | 0:0 | barley-03 |
| 2248514_52 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:21:47 | 2026-12-26 23:29:08 | 00:07:21 | COMPLETED | 0:0 | barley-04 |
| 2248514_53 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:31:28 | 2026-12-26 23:39:05 | 00:07:37 | COMPLETED | 0:0 | barley-04 |
| 2248514_54 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:31:28 | 2026-12-26 23:38:58 | 00:07:30 | COMPLETED | 0:0 | barley-04 |
| 2248514_55 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:31:28 | 2026-12-26 23:38:53 | 00:07:25 | COMPLETED | 0:0 | barley-04 |
| 2248514_56 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:31:28 | 2026-12-26 23:39:06 | 00:07:38 | COMPLETED | 0:0 | barley-04 |
| 2248514_57 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:31:28 | 2026-12-26 23:39:00 | 00:07:32 | COMPLETED | 0:0 | barley-04 |
| 2248514_58 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:32:28 | 2026-12-26 23:39:52 | 00:07:24 | COMPLETED | 0:0 | barley-04 |
| 2248514_59 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:40:03 | 2026-12-26 23:47:29 | 00:07:26 | COMPLETED | 0:0 | barley-04 |
| 2248514_60 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:41:34 | 2026-12-26 23:48:54 | 00:07:20 | COMPLETED | 0:0 | barley-04 |
| 2248514_61 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:41:34 | 2026-12-26 23:49:00 | 00:07:26 | COMPLETED | 0:0 | barley-04 |
| 2248514_62 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:43:05 | 2026-12-26 23:50:26 | 00:07:21 | COMPLETED | 0:0 | barley-04 |
| 2248514_63 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:43:05 | 2026-12-26 23:50:20 | 00:07:15 | COMPLETED | 0:0 | barley-04 |
| 2248514_64 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:43:05 | 2026-12-26 23:50:25 | 00:07:20 | COMPLETED | 0:0 | barley-04 |
| 2248514_65 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:43:35 | 2026-12-26 23:50:59 | 00:07:24 | COMPLETED | 0:0 | barley-03 |
| 2248514_66 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:51:18 | 2026-12-26 23:58:35 | 00:07:17 | COMPLETED | 0:0 | barley-03 |
| 2248514_67 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-26 23:58:53 | 2026-12-27 00:06:14 | 00:07:21 | COMPLETED | 0:0 | barley-03 |
| 2248514_68 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-27 00:00:24 | 2026-12-27 00:08:01 | 00:07:37 | COMPLETED | 0:0 | barley-04 |
| 2248514_69 | `slurm/qaqua_mace_array.sbatch medium` | 2026-12-26 20:31:35 | 2026-12-27 00:00:54 | 2026-12-27 00:05:57 | 00:05:03 | COMPLETED | 0:0 | barley-04 |
| 2259782 | `analysis.check_molecule_order 30870 30674` | 2026-12-27 09:35:15 | 2026-12-27 09:35:39 | 2026-12-27 09:36:22 | 00:00:43 | COMPLETED | 0:0 | wheat-04 |
| 2260114 | `analysis.check_training_data` | 2026-12-27 09:52:16 | 2026-12-27 09:52:33 | 2026-12-27 09:53:34 | 00:01:01 | COMPLETED | 0:0 | wheat-08 |
| 2260147 | `pytest -q -p no:cacheprovider` | 2026-12-27 09:53:43 | 2026-12-27 09:54:33 | 2026-12-27 09:54:54 | 00:00:21 | COMPLETED | 0:0 | wheat-05 |
| 2260148 | `python -` (code read from standard input; contents unknown) | 2026-12-27 09:53:43 | 2026-12-27 09:54:33 | 2026-12-27 09:54:46 | 00:00:13 | COMPLETED | 0:0 | wheat-08 |
| 2260396 | `src.train` (first training run) | 2026-12-27 10:08:02 | 2026-12-27 10:08:32 | 2026-12-27 10:10:37 | 00:02:05 | COMPLETED | 0:0 | oat-04 |
| 2260418_0 | `slurm/sweep.sbatch` (64, 0.0003) | 2026-12-27 10:14:19 | 2026-12-27 10:14:38 | 2026-12-27 10:18:19 | 00:03:41 | COMPLETED | 0:0 | oat-06 |
| 2260418_1 | `slurm/sweep.sbatch` (64, 0.001) | 2026-12-27 10:14:19 | 2026-12-27 10:15:39 | 2026-12-27 10:19:12 | 00:03:33 | COMPLETED | 0:0 | oat-04 |
| 2260418_2 | `slurm/sweep.sbatch` (64, 0.003) | 2026-12-27 10:14:19 | 2026-12-27 10:18:44 | 2026-12-27 10:22:20 | 00:03:36 | COMPLETED | 0:0 | oat-06 |
| 2260418_3 | `slurm/sweep.sbatch` (128, 0.0003) | 2026-12-27 10:14:19 | 2026-12-27 10:22:48 | 2026-12-27 10:29:04 | 00:06:16 | COMPLETED | 0:0 | oat-04 |
| 2260418_4 | `slurm/sweep.sbatch` (128, 0.001) | 2026-12-27 10:14:19 | 2026-12-27 10:22:48 | 2026-12-27 10:28:34 | 00:05:46 | COMPLETED | 0:0 | oat-06 |
| 2260418_5 | `slurm/sweep.sbatch` (128, 0.003) | 2026-12-27 10:14:19 | 2026-12-27 10:28:41 | 2026-12-27 10:36:34 | 00:07:53 | COMPLETED | 0:0 | oat-06 |
| 2260418_6 | `slurm/sweep.sbatch` (256, 0.0003) | 2026-12-27 10:14:19 | 2026-12-27 10:29:11 | 2026-12-27 10:41:42 | 00:12:31 | COMPLETED | 0:0 | oat-04 |
| 2260418_7 | `slurm/sweep.sbatch` (256, 0.001) | 2026-12-27 10:14:19 | 2026-12-27 10:37:15 | 2026-12-27 10:49:39 | 00:12:24 | COMPLETED | 0:0 | oat-06 |
| 2260418_8 | `slurm/sweep.sbatch` (256, 0.003) | 2026-12-27 10:14:19 | 2026-12-27 10:41:59 | 2026-12-27 11:14:25 | 00:32:26 | COMPLETED | 0:0 | oat-04 |

Notes:

- (a) Ran before `time_mace.sbatch` was first committed (`dd393c6`), so the exact
  script and code used are unknown. Jobs 2248371 and 2248372 took only a model
  name and their logs show both the timing and the checks, so that version
  differed from the committed one.
- (b) Also ran before `dd393c6`. The folders they wrote to, `results/resume_test`
  and `results/order_test`, no longer exist. Job 2248445 ended with exit code 1;
  its last command asked for a different chunk size, which the script is written
  to refuse, but its output was not kept, so the cause is unknown.
- Job 2248438 ended with exit code 127 (the shell's code for "command not
  found"). Its output was not kept.
- Jobs 2259782 and 2260114 ran before the scripts they used were committed
  (`12f8302` and `f9ef2d7`), so the exact versions are unknown.
- No job matches `src.split_qaqua`, `src.overfit` or the other `analysis/`
  scripts. Where and when those ran is unknown, except that the split file is
  dated 2026-12-26 20:02:46.

## 3. Environment

- Python 3.12.3, in `.venv` (built from `/usr/bin/python3.12`).
- Full `pip freeze` output: `requirements-lock.txt` (saved 2026-12-27). It lists
  the same packages and versions as `requirements.txt`.
- `torch==2.8.0+cpu` needs the extra index
  `https://download.pytorch.org/whl/cpu` when installing.
- The package versions in use when each job ran were not recorded: unknown.
  `requirements.txt` has not changed since `13c6de4` (2026-12-25).

## 4. Data and model files

Checksums were calculated on 2026-12-27. Sources and dates come from
`data/README.md` and `README.md`; the dates agree with the file timestamps.
The web sources were not checked again.

| File | Source | Downloaded | SHA-256 |
|---|---|---|---|
| `data/3b69/3b69.tar` | Cuby 4, http://cuby4.molecular.cz/dataset_3b69.html | 2026-12-25 | `7e372ee0fa66264ffbc29e93f5e8f531a361dd5e515fd681dab42371a004417a` |
| `data/3b69/3b69_dataset.yaml` | Cuby 4, same page | 2026-12-25 | `780a06ef55b70d755f136349fa37d2176ea02b184f28fbccaddc09143bc1f69b` |
| `data/3b69/3b69_geometry_dictionary.yaml` | Cuby 4, same page | 2026-12-25 | `8375c34848929be5aca31ece476e5341c081eddc02f10a90c0bd505d7d2e587a` |
| `data/3b69/beran/3B-69_geometries.tar.gz` | Beran group, https://beran.chem.ucr.edu/software.html | 2026-12-25 | `5e1edb76df7ffd0a84ba73bb7a3dbdc8296309ade1e85c0958ebc7a6cd04467b` |
| `data/qaqua/3b_data.xyz` | https://github.com/jmbowma/q-AQUA, commit `bea3a16163e8232d44165b76a52d6a633b202d5b` | 2026-12-26 | `a86e82967ba9045d92a0a387f981c543dd7cb1cf478464a06b5e57b4e2452b10` |
| `data/splits/qaqua_split.csv` | Made here by `src/split_qaqua.py` (committed in `4e87f18`) | not downloaded; file dated 2026-12-26 | `ad8011727cb74b599b4690b7dde874208e1a86c6dd7d60efefc4021ea8b4be44` |
| `~/.cache/mace/MACE-OFF23_medium.model` | https://github.com/ACEsuit/mace-off, `mace_off23/`, commit `1239aa2` | 2026-12-26 | `4842c52ad210d6e1f84d6cf1ffa70fae25a7e0d755ed55cf223f43913f587db7` |
| `~/.cache/mace/MACE-OFF23_small.model` | https://github.com/ACEsuit/mace-off, `mace_off23/`, commit `1239aa2` | 2026-12-25 | `165cce4cfec5a34b9c64d4ebf95de15d71106bb584b7291c8470f0749977c46f` |

- All checksums match those written in `README.md` and `data/README.md`, except
  the split file, which had no written checksum before.
- `data/3b69/geometries/` holds 69 `.xyz` files whose contents match `3b69.tar`.
- The medium model was used for the main MACE run, and so for all training. The
  small model was used only for timing and checks.
- MACE downloads from the `main` branch, so commit `1239aa2` is as written in
  `README.md`, not something the file itself records.
- `README.md` and `CLAUDE.md` also name MACE-POLAR-1. No job or script here has
  used it, and its model file is not in `~/.cache/mace`.

## 5. Settings and random seeds

### Split (`src/split_qaqua.py`)

| Setting | Value |
|---|---|
| Random seed | 0 (`numpy.random.default_rng(0).permutation`) |
| Allowed O-H bond length | 0.75 to 1.25 A |
| Molecules required | three waters, found with bond tolerance 0.4 A beyond summed covalent radii |
| Repeated geometries | first copy kept; compared after rounding coordinates to 5 decimals |
| "far" set | largest O-O distance above 6.3 A |
| Remaining trimers | 80% train, 10% validation, 10% test (rest after rounding down) |

Counts in the split file: train 30,974, validation 3,871, test 3,873, far 4,573, excluded_shape 1,775, excluded_copy 266; total 45,332.

Rerun check, 2026-12-27 (Slurm job 2262144, node wheat-07): the unchanged script
was run again with its output in a temporary folder. The new file is identical
to `data/splits/qaqua_split.csv`, with the same SHA-256:
`ad8011727cb74b599b4690b7dde874208e1a86c6dd7d60efefc4021ea8b4be44`.

### MACE run (job 2248514)

| Setting | Value |
|---|---|
| Model | MACE-OFF23 medium |
| Code | commit `dd393c6a1545`, recorded in all 70 output files |
| Sets | train and validation, 34,845 trimers |
| Order seed | 0 (`numpy.random.default_rng(0).permutation`); sets the running order only |
| Chunks | 70, of 500 trimers (345 in the last) |
| Precision, device | float64, CPU |
| Threads | 1 (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`) |
| Descriptors | rotation-invariant only, all layers, 256 per atom, 36 atom rows per trimer |
| Energy conversion | eV x 96.48533212 / 4.184 to kcal/mol |
| Slurm request | partition normal, no GPU, 1 CPU, 4 GB, 1 hour, at most 8 tasks at once |

MACE only evaluates a fixed model here, and the code sets no other seed.

### Training runs

The same in all ten runs:

| Setting | Value |
|---|---|
| Network | 256 inputs, two hidden layers of equal size with SiLU, 1 output per atom; signed sum over 36 rows |
| Target | reference minus MACE three-body energy, kcal/mol |
| Input scaling | mean and std of each descriptor over the training set; std below 1e-6 replaced by 1 |
| Loss | mean squared error |
| Optimizer | Adam; betas 0.9 and 0.999, eps 1e-8, no weight decay (PyTorch defaults) |
| Batch size | 128, reshuffled every epoch |
| Data | 30,974 train, 3,871 validation |
| Precision, device | float32, CPU |
| Seed | `torch.manual_seed(seed)`, set once; controls starting weights and shuffling |
| Saved weights | `best.pt`, from the epoch with the lowest validation RMSE |
| CPUs | 4 per run; the number of threads PyTorch used is unknown |

Different between runs:

| Job | Hidden size | Learning rate | Schedule | Epochs | Seed | Epoch of `best.pt` | Code (inferred) | Output folder |
|---|---|---|---|---|---|---|---|---|
| 2260396 | 64 | 0.001 | constant | 100 | 0 | 100 | `fce718f` | `results/training/h64_lr0.001_seed0` |
| 2260418_0 | 64 | 0.0003 | cosine to 0 | 200 | 0 | 143 | `fb997c0` | `results/sweep/h64_lr0.0003_seed0` |
| 2260418_1 | 64 | 0.001 | cosine to 0 | 200 | 0 | 149 | `fb997c0` | `results/sweep/h64_lr0.001_seed0` |
| 2260418_2 | 64 | 0.003 | cosine to 0 | 200 | 0 | 123 | `fb997c0` | `results/sweep/h64_lr0.003_seed0` |
| 2260418_3 | 128 | 0.0003 | cosine to 0 | 200 | 0 | 122 | `fb997c0` | `results/sweep/h128_lr0.0003_seed0` |
| 2260418_4 | 128 | 0.001 | cosine to 0 | 200 | 0 | 153 | `fb997c0` | `results/sweep/h128_lr0.001_seed0` |
| 2260418_5 | 128 | 0.003 | cosine to 0 | 200 | 0 | 150 | `fb997c0` | `results/sweep/h128_lr0.003_seed0` |
| 2260418_6 | 256 | 0.0003 | cosine to 0 | 200 | 0 | 121 | `fb997c0` | `results/sweep/h256_lr0.0003_seed0` |
| 2260418_7 | 256 | 0.001 | cosine to 0 | 200 | 0 | 140 | `fb997c0` | `results/sweep/h256_lr0.001_seed0` |
| 2260418_8 | 256 | 0.003 | cosine to 0 | 200 | 0 | 167 | `fb997c0` | `results/sweep/h256_lr0.003_seed0` |

- The runs did not record their code version. It is inferred from submission
  times: job 2260396 was submitted 25 seconds after `fce718f`, and job 2260418 in
  the same second as `fb997c0`. The epoch counts and output folders match those
  versions. Uncommitted edits at the time cannot be ruled out.
- The current `train.py` cannot repeat job 2260396: it now runs 200 epochs with a
  cosine schedule. Use the version from `git show fce718f:src/train.py`. It was
  started with `srun --qos=interactive --cpus-per-task=4 --mem=8G --time=01:00:00
  python -u -m src.train`.
- The `log.csv` of each run is committed. The weights (`best.pt`) and the printed
  logs (`results/sweep/<task>.log`) are not.
- `src/overfit.py` is a check, not one of these runs: 10 training trimers, hidden
  size 64, Adam, learning rate 0.001, 2,001 steps on all 10 at once, seed 0. It
  saves nothing, so when it was run is unknown.

### Other seeds

- `analysis/check_qaqua_mace.py`: seed 0 for the random rotations.
- `tests/test_network.py`: seed 0 for the network weights and random descriptors.

## 6. MACE models compared on 3B-69

Added 2026-12-28. Sections 1 to 5 describe the project at `fb997c0`, before these
runs. Where section 4 says that no job has used MACE-POLAR-1, this section replaces it.

| Item | Value |
|---|---|
| Script | `analysis/compare_models_3b69.py`, first committed in `6e2f5ab` before it was run |
| Command | `.venv/bin/python -m analysis.compare_models_3b69` |
| Inputs | `data/3b69/3b69_dataset.yaml`, and `all_trimers.npz` in `results/3b69_mace/{MACE-OFF23_small,medium,MACE-OFF23_large,MACE-OFF24_medium}/` and `results/3b69_polar/medium/` |
| Output | `reports/3b69_model_comparison.md` (both tables below) |
| 95% ranges | 22 non-water kinds resampled whole, 10,000 times, seed 0, 2.5th to 97.5th percentile; same resamples for every model |
| Jobs, model checksums and downloads | `reports/overnight_2026-12-27.md` |

All values are in kcal/mol. Error = model minus reference.

| Model | RMSE, 66 non-water | 95% range | RMSE, 3 water | Average signed error, 66 |
|---|---|---|---|---|
| MACE-OFF23 small | 0.435 | 0.346 to 0.519 | 0.041 | -0.001 |
| MACE-OFF23 medium | 0.299 | 0.219 to 0.388 | 0.171 | -0.016 |
| MACE-OFF23 large | 0.320 | 0.236 to 0.400 | 0.137 | -0.096 |
| MACE-OFF24 medium | 0.246 | 0.179 to 0.312 | 0.137 | +0.035 |
| MACE-POLAR-1 medium | 0.161 | 0.125 to 0.195 | 0.078 | -0.104 |
| Guessing zero | 0.598 | 0.432 to 0.751 | 1.726 | +0.072 |

| Model | RMSE minus MACE-OFF23 medium, 66 non-water | 95% range of difference |
|---|---|---|
| MACE-OFF23 small | +0.136 | +0.053 to +0.222 |
| MACE-OFF23 large | +0.021 | -0.026 to +0.076 |
| MACE-OFF24 medium | -0.053 | -0.109 to +0.015 |
| MACE-POLAR-1 medium | -0.138 | -0.240 to -0.047 |
| Guessing zero | +0.299 | +0.159 to +0.425 |

- The MACE-OFF23 medium file holds its model name and commit (`a8c13d7`), but not the
  model checksum or mace version, because it was made before the runner saved them.
  The checksum in section 4 is of the model file in the cache, which is dated before
  that run. That it is the file the run used is inferred.
- MACE-POLAR-1 was run in one orientation only. Its three-body energy changed by up to
  0.0074 kcal/mol when 6 of the trimers were turned. See the overnight report.

## 7. SHIFT on unseen kinds

Added 2026-12-28.

### Files

| File | What it does | First commit |
|---|---|---|
| `src/shift_network.py`, `tests/test_shift_network.py` | The SHIFT network and its tests | `76dc215` |
| `src/shift_data.py`, `tests/test_shift_data.py` | Matches each atom's four descriptor rows and scales the changes, with tests | `f776b24` |
| `src/shift_curve.py` | Trains SHIFT on water plus some new kinds: `python -m src.shift_curve REPEAT KINDS RATE [--no-extra]` | `f776b24` |
| `slurm/shift_lr.sbatch` | Learning rate runs, water only | `f7132ce` |
| `slurm/shift_curve.sbatch` | Runs on unseen kinds | `0f610ca` |
| `analysis/shift_graph.py` | Tables and `figures/shift_graph.png` (not in git): `python -m analysis.shift_graph` | `d88996f` |
| `analysis/version2_evidence.ipynb` | Source of the physics number, 0.099 (see below) | `2fe8ce0` |
| `reports/shift_curve.md` | Full output of `analysis/shift_graph.py` | with this section |

### Jobs

| Job | What it ran | Code commit | Result |
|---|---|---|---|
| 2270099 (6 tasks) | Learning rates 0.0003, 0.001 and 0.003, with and without extra, 0 new kinds, seed 0 | `f7132ce` | all completed |
| 2270146 (108 tasks) | Repeats 0-10 with 0, 2, 4, 8 and 16 new kinds: with extra at 0.001, without extra at 0.0003 | `0f610ca` | all completed |

- Repeat 0 with 0 new kinds comes from job 2270099 for both versions, which makes 110
  runs. Between the two commits only a docstring in `src/shift_data.py` changed in `src/`.
- Each job used 4 CPUs and 16 GB. Settings are in `settings.json` in each folder of
  `results/shift/`. Those folders are not in git.
- The learning rate rule was committed in `f7132ce`, and the prediction and test rule in
  `d88996f`, each before the runs it covers.

### The physics number

- 0.099 kcal/mol is the RMSE of AIFF (polarization plus dispersion, Table S5) against
  the CCSD(T) reference on the 66 non-water trimers. It is in the saved output of cell 7
  of the notebook, counting from 0, with a 95% range of 0.070 to 0.124.
- The notebook was run on another machine. It reads the supporting information PDF from a
  path that is not in this repository, so it was not rerun here.

## 8. Small first network (control) and first pieces of the physics model

Added 2026-12-28.

### Files

| File | What it does | Commit |
|---|---|---|
| `src/learning_curve.py` | Now takes `--hidden` (default 128) and `--lr` (default 0.0003). Other values save in `results/curve_h<hidden>_lr<lr>/` | `320392b` |
| `slurm/small_lr.sbatch` | Learning rate runs, water only | `320392b` |
| `slurm/small_curve.sbatch` | Runs on unseen kinds | `cff329e` |
| `analysis/control_graph.py` | Tables and `figures/control_graph.png` (not in git): `python -m analysis.control_graph` | `cff329e` |
| `reports/control_curve.md` | Full output of `analysis/control_graph.py` | with this section |
| `src/polarization.py`, `tests/test_polarization.py` | Three-body polarization energy from charges, dipoles and polarizabilities, with tests. Not used in any result yet | `6666cb4` |
| `analysis/check_mace_mdp.py` | Charges and dipoles from MACE-MDP for water and formaldehyde: `python -W ignore -m analysis.check_mace_mdp` | `92489b5` |

### Jobs

| Job | What it ran | Code commit | Result |
|---|---|---|---|
| 2270776 (3 tasks) | Hidden size 22, learning rates 0.0003, 0.001 and 0.003, 0 new kinds, seed 0 | `320392b` | all completed |
| 2270794 (54 tasks) | Hidden size 22, learning rate 0.001, repeats 0-10 with 0, 2, 4, 8 and 16 new kinds | `cff329e` | all completed |

- Repeat 0 with 0 new kinds comes from job 2270776, which makes 55 runs. No file in `src/`
  or `data/splits/` changed between the two commits.
- Water validation RMSE at epoch 200 was 0.0585, 0.0512 and 0.0556 for the three rates in
  the order above, so the rule in `DECISIONS.md` picked 0.001.
- With the default settings, `src/learning_curve.py` before and after the change gave
  identical predictions, logs and weights in a quick run (repeat 0, 8 kinds, 1 epoch).
- Each job used 4 CPUs and 8 GB.

### MACE-MDP model file

| Item | Value |
|---|---|
| Source | https://github.com/Nilsgoe/MACE-MDP, commit `91ca3140b25a272aad79a8baece2563c166fd766`, `models/MACE-MDP.model`, downloaded 2026-12-28 |
| Licence | Academic Software License |
| SHA-256 | `126f8d1602549e6fa0df775c701a5119ddeb0e3738202af8e7aa736de6c2b692` |
| Stored | `~/.cache/mace/MACE-MDP.model`, not in git |

## 9. Physics model (field) and TRIAD

Added 2026-12-28.

### Environment for the quantum calculations

- Python 3.12.3, in `.venv-qc` (not in git), used only for the PySCF jobs. `.venv` was not changed.
- Installed directly: `pyscf==2.15.1`, `numpy==2.5.5`, `scipy==1.18.1`, `pytest==9.2.0`,
  `ase==3.30.0` (needed by the geometry loaders). Full `pip freeze`: `requirements-qc-lock.txt`.

### Jobs

Submitted 2026-12-28. All ran code commit `969c886`.

| Job | What it ran | Result |
|---|---|---|
| 2272028 (68 tasks) | `slurm/monomers_3b69.sbatch`, trimers 1-68 | all completed |
| 2272029 (68 tasks) | `slurm/exchange_3b69.sbatch`, trimers 1-68 | all completed |
| 2272030 (60 tasks) | `slurm/monomers_water.sbatch`, 6,000 water trimers | all completed, none skipped, no NaN |
| 2272031 | `slurm/field_score.sbatch` | failed (NaN), no predictions or score saved |
| 2272032 (55 tasks) | `slurm/triad_curve.sbatch` | 24 failed (NaN), 31 completed but not usable |
| 2272033 | `slurm/triad_graph.sbatch` | never started, because 2272032 had failures |

- Trimer 0 of 3B-69 was run earlier the same day as a short test, for both the single
  molecules and the exchange, with 4 CPUs and code commit `c288d69`. Only Slurm scripts
  changed between the two commits.
- Reason for the failures: the fit gives 21 atoms (19 H, 2 N) in 9 trimers of kinds 14, 15,
  20 and 22 a polarizability of exactly 0. `src/polarization.py` divides by it, which gives
  NaN for those trimers. The 31 completed TRIAD runs all contain NaN physics energies.
- No physics score or TRIAD error was calculated from these jobs.

### Rerun after the fix for polarizabilities of exactly zero

Submitted 2026-12-29. All ran code commit `2155165`, on the quantum results of the jobs above.

| Job | What it ran | Result |
|---|---|---|
| 2291817 | `slurm/field_score.sbatch`: `results/field/`, `reports/field_score.md` | completed |
| 2291818 (55 tasks) | `slurm/triad_curve.sbatch`: repeats 0-10 with 0, 2, 4, 8 and 16 new kinds | all completed, no NaN |
| 2291819 | `slurm/triad_graph.sbatch`: `reports/triad_curve.md`, `figures/triad_graph.png` | completed |

- 2272033 was cancelled. The unusable runs of 2272032 were moved to `results/triad_nan/`.
- The runs in `results/triad/` and `results/triad_nan/` are not in git.
