# Three-body errors in machine-learned interatomic potentials

Three-body energy is an interaction energy that is the non-additive contribution
arising when three atoms or molecules interact. When three particles are close together,
each molecule's electric cloud and intermolecular forces are altered, leaving an
additional force that either stabilizes or destabilizes the pairwise interactions between
each of the molecules. This question matters in biology and drug discovery, because even this
small interaction component can change drug binding (given drugs in protein pockets are 
highly crowded and the drug is often interacting with a lot of ions at once). 

# Project Purpose

Measuring whether MACE-OFF23 and MACE-POLAR-1 reproduce the three-body
contribution to intermolecular energy, benchmarked against coupled-cluster
reference data from 3B-69.

## Results

Error (RMSE, kcal/mol) on 66 trimers from 22 kinds of molecules in the 3B-69 benchmark:

| Model | What it is | Error |
| --- | --- | --- |
| Guessing zero | No model | 0.598 |
| MACE-OFF23 (medium) | Pretrained model, the baseline | 0.299 |
| MACE-OFF23 + network | Small network on frozen MACE, trained on water and 16 other kinds | 0.287 |
| MACE-OFF24 (medium) | Newer pretrained model | 0.246 |
| **Physics** | **Polarization and dispersion, not fitted to any three-body energy** | **0.170** |
| MACE-POLAR-1 (medium) | Pretrained model that includes polarization | 0.161 |
| Physics + network | The physics model plus a small network, 16 other kinds | 0.157 |

- **Physics against MACE-OFF23:** 0.130 lower (95% range 0.055 to 0.200 lower), so 43% lower error.
- **Physics + network against physics alone:** 0.013 lower (95% range 0.036 lower to 0.015 higher).
- **On water,** the network cut MACE-OFF23's error by about 75%, from 0.18 to 0.045.

This means that the combination of physics principles with the model provides the lowest error.

## Evaluation Framework and Testing

- Whole kinds of molecules are held out, never random trimers, because trimers of the same
  kind are too similar.
- Settings are chosen using water only.
- A model counts as better only if the whole 95% range of the difference is on one side of zero.
- Predictions and rules are written in [DECISIONS.md](DECISIONS.md) before most results are seen.
- Two more datasets, 3BHET and S22(3), have not been opened. They are saved for a final test.

## Model Mechanics

The three-body energy is what is left after all the pairs are accounted for:

    E3 = E(ABC) - [E(AB) + E(AC) + E(BC)] + [E(A) + E(B) + E(C)]

**Physics.** Each molecule's charges, dipoles and polarizabilities come from a quantum
calculation on that molecule alone. They give the energy of molecules shifting each
other's electrons (polarization), plus a damped Axilrod-Teller-Muto term (dispersion).

**Networks.** Small PyTorch networks learn what MACE or the physics model gets wrong, from
30,974 water trimers (MACE) or 5,000 (physics) and up to 16 other kinds.

**In progress.** A graph neural network trained directly on atom positions, with no
pretrained model underneath.

## Run it

The physics tests need only NumPy and pytest, and take a few seconds:

    pip install numpy pytest
    pytest tests/test_polarization.py tests/test_dispersion.py

For everything else (Python 3.12, CPU):

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

The quantum calculations use a second environment, `requirements-qc-lock.txt`. Data sources
and download steps are in [data/README.md](data/README.md).

| Folder | Holds |
| --- | --- |
| `src/` | Physics, networks, training and data loading |
| `analysis/` | Scripts that turn results into tables and graphs |
| `reports/` | Results as they were produced |
| `tests/` | Physics and code checks |
| `slurm/` | Job scripts for Stanford's FarmShare cluster |

## Data and models

- 3B-69: Řezáč, Huang, Hobza and Beran, *J. Chem. Theory Comput.* 2015, [doi:10.1021/acs.jctc.5b00281](https://doi.org/10.1021/acs.jctc.5b00281)
- q-AQUA water trimers: Yu et al., *J. Phys. Chem. Lett.* 2022, [doi:10.1021/acs.jpclett.2c00966](https://doi.org/10.1021/acs.jpclett.2c00966)
- MACE-OFF23: [ACEsuit/mace-off](https://github.com/ACEsuit/mace-off)

Uma Sthanu, Stanford University. Work in progress.

