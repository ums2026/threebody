"""Test the water-trained correction networks on 3B-69. RMSE in kcal/mol.

Loads best.pt from the three runs with 128 hidden units and learning rate 0.0003
(seeds 0, 1 and 2), adds each network's correction to MACE, and compares with the
reference energies. Nothing is trained or chosen here. The networks have only
seen water. "Seed average" is the average of the three RMSEs, not the RMSE of the
averaged correction.

Run from the project folder:  .venv/bin/python -m analysis.water_network_on_3b69
"""

from pathlib import Path

import numpy as np
import torch

from src.network import CorrectionNetwork
from src.training_data_3b69 import load_3b69

RUNS = Path(__file__).resolve().parents[1] / "results" / "sweep"
HIDDEN = 128
SEEDS = (0, 1, 2)


def load_network(seed):
    """Return the trained network, scaled with the mean and std it was trained with."""
    state = torch.load(RUNS / f"h{HIDDEN}_lr0.0003_seed{seed}" / "best.pt", weights_only=True)
    network = CorrectionNetwork(state["mean"], state["std"], HIDDEN)
    network.load_state_dict(state)
    return network.eval()


def rmse(errors):
    return np.sqrt((errors**2).mean())


def main():
    data = load_3b69()
    mace, reference = data.mace.numpy(), data.reference.numpy()
    errors = {"MACE alone": mace - reference}
    for seed in SEEDS:
        with torch.no_grad():
            correction = load_network(seed)(data.descriptors, data.signs).double().numpy()
        errors[f"seed {seed}"] = mace + correction - reference

    water = data.crystal == "01"
    subsets = {"water": water, "non-water": ~water}
    subsets |= {f"{g}, non-water": (data.group == g) & ~water for g in ("Low", "Medium", "High")}

    print("RMSE on 3B-69, kcal/mol: medium MACE-OFF23 plus the water-trained correction\n")
    print(f"{'':19s}{'trimers':>8s}{'zero':>9s}" + "".join(f"{name:>12s}" for name in errors)
          + f"{'seed average':>14s}")
    for name, chosen in subsets.items():
        scores = [rmse(e[chosen]) for e in errors.values()]
        print(f"{name:19s}{chosen.sum():8d}{rmse(reference[chosen]):9.4f}"
              + "".join(f"{s:12.4f}" for s in scores) + f"{np.mean(scores[1:]):14.4f}")


if __name__ == "__main__":
    main()
