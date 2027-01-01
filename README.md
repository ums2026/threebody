# Three-body errors in machine-learned interatomic potentials

Three-body energy is the non-additive part of the energy when three atoms or molecules interact. When three molecules are close together, each one's electron cloud is altered by the others, leaving an additional energy that either stabilizes or destabilizes the group beyond its pairwise interactions. This matters in biology and drug discovery, because even this small component can change drug binding: protein pockets are highly crowded, and a drug is often interacting with the protein, water and sometimes ions at once.

## Project Purpose

This project asks whether neural networks can learn three-body energies well enough to work on
kinds of molecules they have never seen, or whether a simple physics model does better. Models
are tested against coupled-cluster reference energies from the 3B-69 benchmark.

![Three-body error on molecules never seen in training](figures/triad_graph.png)

*Lower is better. Every point is tested on kinds of molecules left out of training. Bars show
the 95% range from resampling the 22 kinds. SHIFT is a small network that corrects MACE.
TRIAD is the physics model plus a small network.*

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

Adding physics clearly helped compared with MACE-OFF23. Adding a network on top of the
physics lowered the error slightly, but not enough to be sure it helped.

### A graph neural network, built here and tested on water

Error on 3,871 water trimers kept out of training:

| Model | What it is | Error |
| --- | --- | --- |
| MACE-OFF23 (medium) | Pretrained model, the baseline | 0.180 |
| **Graph neural network** | **Trained from atom positions, with no pretrained model** | **0.049** |
| MACE-OFF23 + network | Small network on frozen MACE | 0.045 |

It has only been trained and tested on water so far, not on new kinds of molecules.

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

**Graph neural network.** About 33,000 weights, trained on 30,974 water trimers. Atoms send
each other messages for three rounds, based on the distances between them. Messages fade
smoothly to zero at 6 Å, so a molecule that is far away contributes exactly nothing. Versions
with one, two and three rounds were compared ([src/own_model.py](src/own_model.py)).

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

## Limits

- The main test has 22 kinds of molecules with three trimers each, all from one benchmark.
- The physics model was added after seeing how MACE and the first network did on this
  benchmark. The two unopened datasets are needed to confirm it.
- On water, MACE-OFF23 is better than the physics model.

## Data and models

- 3B-69: Řezáč, Huang, Hobza and Beran, *J. Chem. Theory Comput.* 2015, [doi:10.1021/acs.jctc.5b00281](https://doi.org/10.1021/acs.jctc.5b00281)
- q-AQUA water trimers: Yu et al., *J. Phys. Chem. Lett.* 2022, [doi:10.1021/acs.jpclett.2c00966](https://doi.org/10.1021/acs.jpclett.2c00966)
- MACE-OFF23: [ACEsuit/mace-off](https://github.com/ACEsuit/mace-off)

Uma Sthanu, Stanford University. Work in progress.

