"""Load the saved 3B-69 MACE results in the format CorrectionNetwork takes.

Trimers have different numbers of atoms. Each one has 4 descriptor rows per atom
(an atom appears in ABC, in two pairs and as a single molecule), so the largest,
with 39 atoms, has 156 rows. Shorter trimers are padded to that length with
descriptors of 0 and a sign of 0. The network multiplies each row's energy by its
sign, so padded rows add nothing.

Everything is matched by trimer id (01a ... 23c), never by position. This only
loads the benchmark: it makes no split, and the mean and std used for scaling
must come from the network's own training data, not from here.
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from analysis.mace_error_3b69 import load_reference
from src.threebody import three_body_energy
from src.training_data import FEATURES, MODEL, PIECE_SIGN

SAVED = Path(__file__).resolve().parents[1] / "results" / "3b69_mace" / "medium" / "all_trimers.npz"


class Trimers3B69(NamedTuple):
    descriptors: torch.Tensor  # (69, rows, 256), float32, 0 in padded rows
    signs: torch.Tensor  # (69, rows), float32: +1, -1, or 0 in padded rows
    target: torch.Tensor  # (69,), float32, reference minus MACE, kcal/mol
    mace: torch.Tensor  # (69,), float64, three-body energy, kcal/mol
    reference: torch.Tensor  # (69,), float64, three-body energy, kcal/mol
    trimer_id: np.ndarray  # (69,), 01a ... 23c
    crystal: np.ndarray  # (69,), 01 ... 23
    group: np.ndarray  # (69,), Low, Medium or High dispersion
    element: np.ndarray  # (69, rows), chemical symbol, "" in padded rows


def load_3b69(rows=None):
    """Return all 69 trimers, padded to the longest one, or to rows if given."""
    with np.load(SAVED) as saved:
        saved = {name: saved[name] for name in saved.files}
    if str(saved["energy_units"]) != "kcal/mol" or str(saved["model_version"]) != MODEL:
        raise ValueError(f"{SAVED}: expected {MODEL} in kcal/mol")

    ids = saved["trimer_id"]
    given = load_reference()  # {trimer id: (group, reference energy)}
    if len(ids) != 69 or set(ids.tolist()) != set(given):
        raise ValueError("MACE and reference do not hold the same 69 trimers")

    # Which rows of the long table belong to each trimer.
    where = [np.flatnonzero(saved["row_trimer"] == trimer_id) for trimer_id in ids]
    if [len(w) for w in where] != (4 * saved["n_atoms"]).tolist():
        raise ValueError("a trimer does not have 4 descriptor rows per atom")
    longest = max(len(w) for w in where)
    rows = longest if rows is None else rows
    if rows < longest:
        raise ValueError(f"rows must be at least {longest}, got {rows}")

    descriptors = np.zeros((69, rows, FEATURES), dtype=np.float32)
    signs = np.zeros((69, rows), dtype=np.float32)
    element = np.full((69, rows), "", dtype="<U2")
    for i, w in enumerate(where):
        descriptors[i, : len(w)] = saved["descriptors"][w]
        signs[i, : len(w)] = [PIECE_SIGN[piece] for piece in saved["row_piece"][w].tolist()]
        element[i, : len(w)] = saved["row_element"][w]

    labels = saved["piece_labels"].tolist()
    mace = three_body_energy(dict(zip(labels, saved["energies"].T)))
    reference = np.array([given[trimer_id][1] for trimer_id in ids.tolist()])
    if not (np.isfinite(descriptors).all() and np.isfinite(mace).all()):
        raise ValueError(f"{SAVED}: contains non-finite numbers")

    return Trimers3B69(
        descriptors=torch.from_numpy(descriptors),
        signs=torch.from_numpy(signs),
        target=torch.from_numpy(reference - mace).float(),  # subtracted in float64
        mace=torch.from_numpy(mace),
        reference=torch.from_numpy(reference),
        trimer_id=ids,
        crystal=saved["crystal"],
        group=np.array([given[trimer_id][0] for trimer_id in ids.tolist()]),
        element=element,
    )
