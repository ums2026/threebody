# Three-body errors in machine-learned interatomic potentials

Measuring whether MACE-OFF23 and MACE-POLAR-1 reproduce the three-body
contribution to intermolecular energy, benchmarked against coupled-cluster
reference data from 3B-69.

## Status

Phase 1: environment. Nothing validated yet.

## Setup

Uses a plain Python virtual environment in `.venv` (built with Python 3.12.3,
CPU only). No conda. From the project folder:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
    pytest
    python first_energy.py

The extra index is needed because the CPU build `torch==2.8.0+cpu` is hosted by
PyTorch, not PyPI. Keep torch at 2.8.0: e3nn 0.4.4 failed with torch 2.16.0,
where `torch.jit.script` was removed.

`first_energy.py` prints the energy of one water molecule in eV, as a check that
the installation works. MACE downloads its checkpoint to `~/.cache/mace` on first use.

## Model checkpoints

Record exact versions here as you download them.

| Model | Checkpoint file | Version / date | Source |
| --- | --- | --- | --- |
| MACE-OFF23 (small) | `MACE-OFF23_small.model` | Repo commit `1239aa2` (2024-04-04), the last to change this file; downloaded 2026-12-25 | [ACEsuit/mace-off](https://github.com/ACEsuit/mace-off/tree/main/mace_off23) |
| MACE-OFF23 (medium) | `MACE-OFF23_medium.model` | Repo commit `1239aa2` (2024-04-04), the last to change this file; downloaded 2026-12-26 | [ACEsuit/mace-off](https://github.com/ACEsuit/mace-off/tree/main/mace_off23) |

SHA-256 of `MACE-OFF23_small.model`:
`165cce4cfec5a34b9c64d4ebf95de15d71106bb584b7291c8470f0749977c46f`

SHA-256 of `MACE-OFF23_medium.model`:
`4842c52ad210d6e1f84d6cf1ffa70fae25a7e0d755ed55cf223f43913f587db7`

## Layout

    data/        3B-69 geometries and reference energies. READ-ONLY.
    src/         Decomposition, model runners, correction term.
    analysis/    Scripts that turn results into figures.
    results/     Append-only CSVs. One row per subsystem calculation.
    figures/     Generated. Never edited by hand.
    tests/       Physics and regression tests.
    paper/       Draft.
