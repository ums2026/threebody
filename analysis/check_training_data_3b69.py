"""Check src/training_data_3b69.py, and compare 3B-69 descriptors with water's.

Reports numbers only. No trained network is run: the padding check uses random
weights, and only the mean and std are read from the trained water networks.
Run on a compute node, from the project folder:
    srun --cpus-per-task=2 --mem=12G --time=00:15:00 \
        .venv/bin/python -m analysis.check_training_data_3b69
"""

from pathlib import Path

import numpy as np
import torch

from src.network import CorrectionNetwork
from src.qaqua import load_qaqua
from src.training_data import CHUNKS, load_set
from src.training_data_3b69 import load_3b69

RUNS = [Path("results/sweep") / f"h128_lr0.0003_seed{seed}" for seed in (0, 1, 2)]


def rmse(x):
    return x.double().square().mean().sqrt().item()


def check_loader(data):
    water = data.crystal == "01"
    print("1. Loader")
    for name, value in data._asdict().items():
        print(f"  {name:12s}{str(tuple(value.shape)):16s}{value.dtype}")
    print(f"  target RMSE: {(~water).sum()} non-water {rmse(data.target[~water]):.4f}, "
          f"{water.sum()} water {rmse(data.target[water]):.4f}")
    print(f"  largest |sum of signs| in a trimer: {data.signs.sum(dim=1).abs().max().item():g}")
    used = (data.signs != 0).sum(dim=1)
    print(f"  used rows per trimer: {used.min().item()} to {used.max().item()}")


def check_padding(data, mean, std):
    torch.manual_seed(0)
    network = CorrectionNetwork(mean, std, 128)  # random weights
    more = load_3b69(rows=data.signs.shape[1] + 100)
    with torch.no_grad():
        usual = network(data.descriptors, data.signs)
        extra = network(more.descriptors, more.signs)
        alone = torch.cat([network(d[s != 0][None], s[s != 0])
                           for d, s in zip(data.descriptors, data.signs)])
        # Control: giving padding a sign of 1 must change the output.
        control = network(more.descriptors, torch.where(more.signs == 0, 1.0, more.signs))
    print("\n2. Padding, 128 hidden units, random weights: largest change in the output")
    print(f"  typical output size (RMS)            {rmse(usual):.2e}")
    print(f"  100 more padded rows                 {(extra - usual).abs().max().item():.2e}")
    print(f"  no padding, one trimer at a time     {(alone - usual).abs().max().item():.2e}")
    print(f"  control: padding given a sign of 1   {(control - usual).abs().max().item():.2e}")


def distances(name, descriptors, mean, std):
    """Print the size of (descriptor - mean) / std over all rows and all 256 descriptors."""
    z = ((descriptors - mean) / std).abs().numpy()
    row, column = np.unravel_index(z.argmax(), z.shape)
    print(f"  {name:26s}{len(z):10d}{np.median(z):10.2f}{z[row, column]:12.1f}"
          f"     {column:3d} (std {std[column]:.1e})")


def main():
    states = [torch.load(run / "best.pt", weights_only=True) for run in RUNS]
    mean, std = states[0]["mean"], states[0]["std"]
    same = all(torch.equal(s["mean"], mean) and torch.equal(s["std"], std) for s in states)

    data = load_3b69()
    check_loader(data)
    check_padding(data, mean, std)

    print("\n3. Standard deviations from the water training mean")
    print(f"  mean and std identical in all three seeds: {same}")
    print(f"  descriptors whose std was replaced by 1: {(std == 1).sum().item()} of {len(std)}")
    print(f"  smallest std {std.min():.1e}, median {std.median():.1e}, largest {std.max():.1e}")
    print(f"  {'':26s}{'rows':>10s}{'median':>10s}{'largest':>12s}     at descriptor")
    train = load_set("train")
    # load_set checks that every chunk has this same row layout.
    with np.load(sorted(CHUNKS.glob("chunk_*.npz"))[0]) as chunk:
        elements = np.array(load_qaqua().elements)[chunk["row_atom"]]
    for symbol in "HO":
        rows = torch.from_numpy(np.flatnonzero(elements == symbol))
        distances(f"water training {symbol}", train.descriptors[:, rows].flatten(0, 1), mean, std)
    del train
    water = (data.crystal == "01")[:, None]
    for name, trimers, symbols in (("3B-69 water", water, "HO"), ("3B-69 non-water", ~water, "HCNO"),
                                   ("3B-69 all", water | ~water, "HCNO")):
        for symbol in symbols:
            chosen = torch.from_numpy((data.element == symbol) & trimers)
            distances(f"{name} {symbol}", data.descriptors[chosen], mean, std)


if __name__ == "__main__":
    main()
