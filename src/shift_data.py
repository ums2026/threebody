"""Match each atom's four descriptions and turn them into changes for ShiftNetwork."""
from typing import NamedTuple

import numpy as np
import torch

from src.shift_network import shift_features
from src.training_data import CHUNKS
from src.training_data_3b69 import SAVED

SMALLEST_SCALE = 1e-6


class ShiftSet(NamedTuple):
    change_b: torch.Tensor  # (trimers, atoms, 256)
    change_c: torch.Tensor
    extra: torch.Tensor

    def pick(self, rows):
        return ShiftSet(*[part[rows] for part in self])


def match_rows(pieces, atoms):
    """For each atom, the row where it is alone, in each of its pairs, and in ABC."""
    found = {}
    for row, (piece, atom) in enumerate(zip(pieces, atoms)):
        found.setdefault(atom, []).append((len(piece), piece, row))
    order = []
    for atom in sorted(found):
        names = [piece for _, piece, _ in sorted(found[atom])]
        alone = names[0]
        pairs = [pair for pair in ("AB", "AC", "BC") if alone in pair]
        if len(alone) != 1 or names != [alone, *pairs, "ABC"]:
            raise ValueError(f"atom {atom} is in {names}, expected one single, two pairs and ABC")
        order.append([row for _, _, row in sorted(found[atom])])
    return np.array(order)


def water_order():
    """The matched rows for water. load_set checks that every file has the same layout."""
    with np.load(sorted(CHUNKS.glob("chunk_*.npz"))[0]) as saved:
        return match_rows(saved["row_piece"].tolist(), saved["row_atom"].tolist())


def water_shifts(water):
    alone, with_b, with_c, with_both = water_order().T
    d = water.descriptors
    return ShiftSet(*shift_features(d[:, alone], d[:, with_b], d[:, with_c], d[:, with_both]))


def orders_3b69(new):
    """The matched rows of each 3B-69 trimer, in the row order load_3b69 uses."""
    with np.load(SAVED) as saved:
        row_trimer, row_piece, row_atom = saved["row_trimer"], saved["row_piece"], saved["row_atom"]
    orders = []
    for i, trimer_id in enumerate(new.trimer_id.tolist()):
        where = np.flatnonzero(row_trimer == trimer_id)
        order = match_rows(row_piece[where].tolist(), row_atom[where].tolist())
        elements = new.element[i][order]
        if (elements != elements[:, :1]).any():
            raise ValueError(f"{trimer_id}: an atom changes element between pieces")
        orders.append(order)
    return orders


def shifts_3b69(new):
    """Changes for all 69 trimers, with zeros for atoms a smaller trimer does not have."""
    orders = orders_3b69(new)
    most = max(len(order) for order in orders)
    parts = [torch.zeros(len(orders), most, new.descriptors.shape[-1]) for _ in range(3)]
    for i, order in enumerate(orders):
        alone, with_b, with_c, with_both = new.descriptors[i][order].unbind(dim=1)
        for part, change in zip(parts, shift_features(alone, with_b, with_c, with_both)):
            part[i, : len(order)] = change
    return ShiftSet(*parts)


def mean_square(part):
    """Average square of each of the 256 numbers, over atoms that changed at all."""
    rows = part.flatten(0, -2).double()
    rows = rows[(rows != 0).any(dim=-1)]
    return (rows ** 2).mean(dim=0)


def scales(water, new=None):
    """The typical size of each change. Water and new molecules count equally."""
    results = []
    for parts in [("change_b", "change_c"), ("extra",)]:
        def size(shifts):
            return torch.stack([mean_square(getattr(shifts, name)) for name in parts]).mean(dim=0)
        square = size(water) if new is None else (size(water) + size(new)) / 2
        scale = square.sqrt()
        scale = torch.where(scale < SMALLEST_SCALE, torch.ones_like(scale), scale)
        results.append(scale.float())
    return results
