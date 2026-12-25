# Three-body errors in machine-learned interatomic potentials

Measuring whether MACE-OFF23 and MACE-POLAR-1 reproduce the three-body
contribution to intermolecular energy, benchmarked against coupled-cluster
reference data from 3B-69.

## Status

Phase 1: environment. Nothing validated yet.

## Setup

    conda env create -f environment.yml
    conda activate threebody
    pytest

## Model checkpoints

Record exact versions here as you download them.

| Model | Checkpoint file | Version / date | Source |
| --- | --- | --- | --- |
|  |  |  |  |

## Layout

    data/        3B-69 geometries and reference energies. READ-ONLY.
    src/         Decomposition, model runners, correction term.
    analysis/    Scripts that turn results into figures.
    results/     Append-only CSVs. One row per subsystem calculation.
    figures/     Generated. Never edited by hand.
    tests/       Physics and regression tests.
    paper/       Draft.
