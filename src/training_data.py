"""Load saved MACE descriptors and energies as tensors for the correction network.

Only train and validation can be loaded. Everything is matched by trimer_index,
which is the trimer's place in the q-AQUA file, and never by row number.

Trimers come back in the order of the saved chunks. That is a fixed random order
(see src/run_qaqua_mace.py), so limit=N gives a random mix, the same every time.
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from src.qaqua import load_qaqua
from src.run_qaqua_mace import trimers_in
from src.threebody import three_body_energy

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "results" / "qaqua_mace" / "medium" / "train-validation"
MODEL = "MACE-OFF23_medium"
SETS = ("train", "validation")
ROWS, FEATURES = 36, 256

# Sign of each piece in the three-body energy (src/threebody.py).
PIECE_SIGN = {"ABC": 1, "AB": -1, "AC": -1, "BC": -1, "A": 1, "B": 1, "C": 1}

# A descriptor whose standard deviation is below this is treated as constant.
SMALLEST_STD = 1e-6


class TrimerSet(NamedTuple):
    name: str  # "train" or "validation"
    descriptors: torch.Tensor  # (n, 36, 256), float32
    signs: torch.Tensor  # (36,), float32, one per descriptor row
    target: torch.Tensor  # (n,), float32, reference minus MACE, kcal/mol
    mace: torch.Tensor  # (n,), float64, three-body energy, kcal/mol
    reference: torch.Tensor  # (n,), float64, three-body energy, kcal/mol
    trimer_index: torch.Tensor  # (n,), int64


def load_set(name, limit=None):
    """Return a TrimerSet for "train" or "validation", or its first limit trimers."""
    if name not in SETS:
        raise ValueError(f"set must be one of {SETS}, got {name!r}")
    wanted = trimers_in((name,))
    n = len(wanted) if limit is None else limit
    if not 1 <= n <= len(wanted):
        raise ValueError(f"limit must be 1-{len(wanted)}, got {limit}")

    descriptors = np.empty((n, ROWS, FEATURES), dtype=np.float32)
    mace = np.empty(n)
    trimer_index = np.empty(n, dtype=np.int64)
    layout = None
    filled = 0

    for path in sorted(CHUNKS.glob("chunk_*.npz")):
        if filled == n:
            break
        with np.load(path) as saved:
            if str(saved["energy_units"]) != "kcal/mol" or str(saved["model_version"]) != MODEL:
                raise ValueError(f"{path}: expected {MODEL} in kcal/mol")
            this_layout = (saved["row_piece"].tolist(), saved["row_atom"].tolist())
            if layout is None:
                layout = this_layout
            elif this_layout != layout:
                raise ValueError(f"{path}: descriptor rows are laid out differently")

            # Rows of this file that belong to the set. One mask picks the index,
            # energies and descriptors together, so they stay paired.
            rows = np.flatnonzero(np.isin(saved["trimer_index"], wanted))[: n - filled]
            place = slice(filled, filled + len(rows))
            trimer_index[place] = saved["trimer_index"][rows]
            labels = saved["piece_labels"].tolist()
            mace[place] = three_body_energy(dict(zip(labels, saved["energies"][rows].T)))
            descriptors[place] = saved["descriptors"][rows]
            filled += len(rows)

    if filled != n:
        raise ValueError(f"{name}: found {filled} of {n} trimers in {CHUNKS}")
    if len(np.unique(trimer_index)) != n:
        raise ValueError(f"{name}: a trimer appears twice")
    if not (np.isfinite(descriptors).all() and np.isfinite(mace).all()):
        raise ValueError(f"{name}: contains non-finite numbers")

    # trimer_index is the place in the q-AQUA file, so this looks up by index.
    reference = load_qaqua().energies[trimer_index]
    signs = [PIECE_SIGN[piece] for piece in layout[0]]
    return TrimerSet(
        name=name,
        descriptors=torch.from_numpy(descriptors),
        signs=torch.tensor(signs, dtype=torch.float32),
        target=torch.from_numpy(reference - mace).float(),  # subtracted in float64
        mace=torch.from_numpy(mace),
        reference=torch.from_numpy(reference),
        trimer_index=torch.from_numpy(trimer_index),
    )


def raw_mean_std(train):
    """Return the mean and standard deviation of each descriptor, in float64.

    Taken over all 36 rows of every trimer, hydrogen and oxygen together, because
    those are the rows the network sees. Summed in float64, 1,000 trimers at a time.
    """
    if train.name != "train":
        raise ValueError(f"mean and std must come from train, got {train.name!r}")
    count = train.descriptors.shape[0] * train.descriptors.shape[1]
    total = torch.zeros(FEATURES, dtype=torch.float64)
    for part in train.descriptors.split(1000):
        total += part.double().sum(dim=(0, 1))
    mean = total / count
    squares = torch.zeros(FEATURES, dtype=torch.float64)
    for part in train.descriptors.split(1000):
        squares += ((part.double() - mean) ** 2).sum(dim=(0, 1))
    return mean, (squares / count).sqrt()


def descriptor_mean_std(train):
    """Return (mean, std) as float32 tensors of shape (256,), for CorrectionNetwork.

    A std below SMALLEST_STD is replaced by 1: that descriptor carries no
    information, and dividing by its tiny std would only magnify rounding noise.
    """
    mean, std = raw_mean_std(train)
    std = torch.where(std < SMALLEST_STD, torch.ones_like(std), std)
    return mean.float(), std.float()
