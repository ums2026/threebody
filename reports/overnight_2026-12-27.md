# Overnight runs, 2026-12-27: more MACE models on 3B-69

No errors against the reference energies were calculated for these models.
Nothing was trained. The 3BHET and S22(3) energies were not opened.
Drafted by Claude Code.

| Job | What it runs | Output folder | Commit | How to check it |
|---|---|---|---|---|
| 2267225 `3b69_MACE-OFF23_small` | MACE-OFF23 small, 7 pieces of 69 trimers, float64 | `results/3b69_mace/MACE-OFF23_small/` | `af1186e` | `cat slurm/logs/3b69_MACE-OFF23_small_2267225.out` |
| 2267226 `3b69_MACE-OFF23_large` | MACE-OFF23 large, 7 pieces of 69 trimers, float64 | `results/3b69_mace/MACE-OFF23_large/` | `af1186e` | `cat slurm/logs/3b69_MACE-OFF23_large_2267226.out` |
| 2267374 `3b69_MACE-OFF24_medium` | MACE-OFF24 medium, 7 pieces of 69 trimers, float64 | `results/3b69_mace/MACE-OFF24_medium/` | `9b679bb` | `cat slurm/logs/3b69_MACE-OFF24_medium_2267374.out` |
| 2267457 `3b69_MACE-POLAR-1_medium` | MACE-POLAR-1 medium, 7 pieces of 69 trimers, float64, charge 0, spin 1 | `results/3b69_polar/medium/` | `a14658a` | `cat slurm/logs/3b69_MACE-POLAR-1_medium_2267457.out` |

Status of all jobs: `sacct -j 2267225,2267226,2267374,2267457 -o JobID,JobName%25,State,Elapsed,ExitCode`

Result: all four COMPLETED, exit code 0:0. OFF24 (2 min 17 s) and POLAR (3 min 57 s)
pass the file checks: 69 trimers, no NaN or infinity, all labels right. OFF24 also
matches every other point below (E3 changes at most 5.8e-11 when turned or reordered).
**POLAR does not pass the rotation check. See the next section.**

For OFF23 small and large: small took 32 s and large 6 min 16 s,
including the checks. Both of those logs match every point below. The largest change in E3
from rotating or reordering was 2.3e-10 kcal/mol; the smallest change in the
control was 2.4e-04.

## Read this first: two things POLAR does that the OFF models do not

**1. Turning a trimer changes its energy.** Exact physics says it should not. Largest
change in E3 from the saved orientation, over one 90 degree turn and 8 random turns
(job 2267487, `analysis/rotation_polar.py`):

| Trimer | 01a | 03b | 08a | 13b | 19c | 23a |
|---|---|---|---|---|---|---|
| kcal/mol | 7.4e-03 | 1.0e-03 | 1.6e-03 | 3.1e-04 | 7.3e-04 | 1.7e-03 |

- For 03b, turning changed E3 more (7.5e-04) than the control did (1.9e-04).
- Cause: `graph_longrange` replaces each atomic dipole with small charges placed 0.02 A
  (energy) and 0.1 A (features) along +x, +y and +z. So the answer depends a little on
  which way the axes point. The local part of the model changes by less than 1e-05.
  Shifting or reordering the molecules changes nothing beyond rounding.
- Only 6 of 69 trimers were tried, so other trimers could change more.

**2. E3 does not go to zero when a molecule is far away.** For 23a (jobs 2267408 and
2267413, `analysis/far_apart.py`), in kcal/mol:

| Molecule moved | 50 A | 100 A | 200 A | 1000 A |
|---|---|---|---|---|
| A | -7.9e-04 | -5.4e-04 | -5.0e-04 | -5.1e-04 |
| B | -6.1e-04 | -4.4e-04 | -4.1e-04 | -4.2e-04 |
| C | -4.3e-03 | -4.3e-03 | -4.4e-03 | -4.4e-03 |

- MACE-OFF24 through the same code gives exactly 0, so our splitting and formula are
  not the cause.
- The model fixes the total charge of the whole system, not of each molecule. It leaves
  about -0.002 electron charges on the distant molecule, at any distance.

No pass mark was set for "close to zero". Claude judged these small enough to go on,
because they are at most 3% of the predicted error of 0.17.

**For you to decide:** whether to run POLAR in one orientation (as now) or average over
several, and what to say about both effects in the paper.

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

## Added later the same night: MACE-OFF24 and MACE-POLAR-1

| | MACE-OFF24 medium | MACE-POLAR-1 medium |
|---|---|---|
| Web address | https://raw.githubusercontent.com/ACEsuit/mace-off/main/mace_off24/MACE-OFF24_medium.model | https://github.com/ACEsuit/mace-foundations/releases/download/mace_polar_1/MACE-POLAR-1-M.model |
| Licence | Academic Software License (`LICENSE.md` in that repository) | Academic Software License (stated on the release page) |
| Size | 18,375,569 bytes | 68,133,235 bytes |
| sha256 | `e5ccf5837f685899811a68754e7c994393bfd1a81720393b03c643b46c70bc69` | `fab8b8713c832f31a2a853aaa22fd638be8a369cbf5095e6b3e982a18d10e93a` |
| Download check | matches the file id on GitHub | matches the sha256 on GitHub |
| One-trimer test (23a, twice) | job 2267369: no NaN, difference 0 | job 2267408: no NaN, difference 0 |

Both files are in `~/.cache/mace/`, outside git.

- **Environment:** `.venv` cannot run POLAR because `graph_longrange` is missing. The
  first attempt at `.venv-polar` worked. It has the same package versions as `.venv`
  plus `graph_longrange` 0.4.4, listed in `requirements-polar-lock.txt`. `.venv` was not changed.
- **POLAR descriptors:** mace does not provide them for this model, so the runner takes
  the same kind of numbers itself. Assumption: these are the ones you would want. They
  come from the local part of the model and contain nothing about its long-range charges.
- **POLAR precision:** the file is stored in float32 and converted to float64 on loading.
- **Unchanged:** the three earlier `all_trimers.npz` files have the same checksums as before.
- **Extra jobs:** 2267410 and 2267412 did nothing, because the script was in `/tmp`,
  which compute nodes cannot see. 2267413 repeated them. 2267425 confirmed that the
  checks still work for OFF23 small and medium after the code change.

Skipped: nothing in Parts 0 to 2. Not committed, because it was not asked for:
`results/curve/`, `results/curve_quick/` and the logs in `results/sweep/`.
