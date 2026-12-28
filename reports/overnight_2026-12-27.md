# Overnight runs, 2026-12-27: more MACE models on 3B-69

No errors against the reference energies were calculated for these models.
Nothing was trained. The 3BHET and S22(3) energies were not opened.
Drafted by Claude Code.

| Job | What it runs | Output folder | Commit | How to check it |
|---|---|---|---|---|
| 2267225 `3b69_MACE-OFF23_small` | MACE-OFF23 small, 7 pieces of 69 trimers, float64 | `results/3b69_mace/MACE-OFF23_small/` | `af1186e` | `cat slurm/logs/3b69_MACE-OFF23_small_2267225.out` |
| 2267226 `3b69_MACE-OFF23_large` | MACE-OFF23 large, 7 pieces of 69 trimers, float64 | `results/3b69_mace/MACE-OFF23_large/` | `af1186e` | `cat slurm/logs/3b69_MACE-OFF23_large_2267226.out` |
| Not submitted | MACE-OFF24 medium | none | none | mace 0.3.17 does not list it |

Status of both jobs: `sacct -j 2267225,2267226 -o JobID,JobName%25,State,Elapsed,ExitCode`

Result: both COMPLETED, exit code 0:0. Small took 32 s and large 6 min 16 s,
including the checks. Both logs match every point below. The largest change in E3
from rotating or reordering was 2.3e-10 kcal/mol; the smallest change in the
control was 2.4e-04.

## What a good run looks like

- The state is COMPLETED and the exit code is 0:0.
- The log says 69 trimers, NaN 0, infinite 0, and True on all four "agrees with
  the geometry files" lines.
- For trimers 03b and 23a, rotating or reordering the molecules changes E3 by
  rounding only, and the control (one atom moved 0.01 A) changes it far more.
- The folder holds `all_trimers.npz` and `run_info.json`. The second one gives the
  model checksum, mace version and git commit as plain text.

The log prints how much energies change in the checks, not the errors.

## Tests before submitting (job 2267216)

Trimer 23a (39 atoms, the most in 3B-69), run twice with the model loaded again
each time. Energies and descriptors were compared.

| Model | NaN or infinity | Largest difference between runs | Model file sha256 |
|---|---|---|---|
| MACE-OFF23 small | none | 0 | `165cce4cfec5a34b9c64d4ebf95de15d71106bb584b7291c8470f0749977c46f` |
| MACE-OFF23 large | none | 0 | `a29e397dbf3e7a24ac50a9b0dfc919bd5a62efa346f5895a6237b0950c1d76f4` |

The existing medium file, `results/3b69_mace/medium/all_trimers.npz`, has the same
checksum before and after the code changes.
