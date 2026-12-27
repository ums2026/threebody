# Session report, 2026-12-26: medium MACE-OFF23 on q-AQUA

Facts about what was built and run. No errors against the reference energies
were calculated, no test or far trimers were run, and no results are interpreted.
Drafted by Claude Code.

## Job

- Slurm array job 2248514, 70 tasks, at most 8 at once, one core each.
- Status when this was written: submitted, waiting in the queue.
- Code: commit `dd393c6`, branch `mace-qaqua-run`. Each output file records its commit.
- Input: 34,845 trimers (30,974 train, 3,871 validation).
- Output: `results/qaqua_mace/medium/train-validation/chunk_0000.npz` to `chunk_0069.npz`.
- Expected: about 14.4 core-hours, so about 1.8 hours at 8 at once, plus queueing.
- Expected disk: 2.57 GB. Home quota is 50 GB (FarmShare documentation); about 2 GB was in use.

## Built

- `src/runners/mace.py`: MACE-OFF23 in float64; the only place eV becomes kcal/mol.
- `src/run_qaqua_mace.py`: seven piece energies and per-atom descriptors per trimer.
- `analysis/check_qaqua_mace.py`: hand-check table and rotation check.
- `slurm/time_mace.sbatch`, `slurm/qaqua_mace_array.sbatch`: timing and full run.

## Order of the trimers

Chunks were in file order. They are now cut from one random order of all train
and validation trimers (seed 0), 500 per chunk and 345 in the last. The split
itself did not change. Checked: every trimer appears exactly once, the order
repeats, and validation trimers are 8.2-14.2% of each chunk (11.1% overall).

## Timing: 100 training trimers, one core, Xeon 6148

| | Small | Medium |
|---|---|---|
| Seconds per trimer | 0.49-0.56 (two runs) | 1.49 (one run) |
| Bytes per trimer | 55,389 | 73,822 |
| Cutoff per layer, 2 layers | 4.5 A | 5.0 A |

## Checks

| Check | Small | Medium |
|---|---|---|
| Largest change in E3 on rotation, 100 trimers (kcal/mol) | 2.9e-11 | 0 |
| Smallest change in E3 when one H moves 0.01 A, 10 trimers (kcal/mol) | 4.7e-06 | 1.2e-04 |
| Largest descriptor change on rotation, 10 trimers | 4.2e-15 | 1.3e-14 |

- One float64 rounding step near E(ABC) is 2.9e-11 kcal/mol.
- Resuming was tested with the small model: a killed run left no output file, a
  rerun finished the chunk, and a further rerun skipped it.
- Tests: 2 passed, 4 skipped. The skipped ones are still to be written.

Trimer 0, medium, kcal/mol, for redoing by hand:

| A | B | C | AB | AC | BC | ABC | E3 |
|---|---|---|---|---|---|---|---|
| -47991.72081516 | -47991.72688881 | -47991.72927438 | -95987.79254605 | -95988.17726143 | -95988.08993374 | -143991.09957259 | -2.21680973 |

## Assumptions and limits

- The time estimate comes from 100 trimers on one CPU type. Speed varies by node.
- Descriptors are the rotation-invariant ones from both layers (256 per atom).
- Rotation was checked with one random rotation per trimer.

## Still to do

- [ ] Check that all 70 files exist and hold the expected trimers.
- [ ] Redo the trimer 0 sum by hand.
- [ ] Write the skipped tests: far-apart, permutation, translation and rotation,
      and the frozen reference set.
- [ ] Decide whether to reword the top of DECISIONS.md. It says the rules were set
      "before running MACE", but the model was chosen after the timing runs on 100
      training trimers.
