"""Load everything TRIAD needs: the physics energy, what it misses, and the network's inputs."""
import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from src.dispersion import three_body_dispersion
from src.polarization import three_body_polarization
from src.shift_data import ShiftSet, orders_3b69, shifts_3b69, water_order, water_shifts
from src.training_data import load_set
from src.training_data_3b69 import load_3b69

MONOMERS = Path("results/monomers_3b69/aug-cc-pvtz")
WATER = Path("results/monomers_water/aug-cc-pvtz")
ENOUGH_WATER = 1500


def check(name, field):
    if not torch.isfinite(field).all():
        raise SystemExit(f"{int((~torch.isfinite(field)).sum())} physics energies are NaN or infinite in {name}")


class TriadSet(NamedTuple):
    shifts: ShiftSet
    field: torch.Tensor  # the physics energy, kcal/mol
    missing: torch.Tensor  # reference minus physics: what the network learns
    average: torch.Tensor  # average MACE description of the trimer's atoms


def field_energy(path):
    """Polarization + dispersion for one saved 3B-69 trimer."""
    with np.load(path) as t:
        return (three_body_polarization(t["positions"], t["charges"], t["dipoles"],
                                        t["polarizabilities"], t["molecule"])
                + three_body_dispersion(t["elements"].tolist(), t["positions"],
                                        t["polarizabilities"], t["molecule"]))


def load_new():
    new = load_3b69()
    field = np.array([field_energy(MONOMERS / f"{name}.npz") for name in new.trimer_id.tolist()])
    average = torch.stack([new.descriptors[i][order[:, 3]].mean(dim=0) for i, order in enumerate(orders_3b69(new))])
    field = torch.from_numpy(field)
    check("3B-69", field)
    missing = (new.reference.double() - field).float()
    return new, TriadSet(shifts_3b69(new), field, missing, average)


def load_water():
    """The water trimers whose physics is finished, as (training, validation)."""
    physics = {}
    for path in sorted(WATER.glob("task_*.npz")):
        with np.load(path) as saved:
            total = saved["polarization"] + saved["dispersion"]
            physics.update(zip(saved["trimer_index"].tolist(), total.tolist()))
    with open("data/splits/triad_water.csv") as file:
        chosen = [(row["set"], int(row["trimer_index"])) for row in csv.DictReader(file)]
    results = []
    for name in ("train", "validation"):
        water = load_set(name)
        place = {int(index): row for row, index in enumerate(np.asarray(water.trimer_index).tolist())}
        wanted = [index for role, index in chosen if role == name and index in physics]
        rows = torch.tensor([place[index] for index in wanted])
        field = torch.tensor([physics[index] for index in wanted], dtype=torch.float64)
        check(f"water {name}", field)
        average = water.descriptors[rows][:, water_order()[:, 3]].mean(dim=1)
        small = water._replace(descriptors=water.descriptors[rows])
        missing = (water.reference[rows].double() - field).float()
        results.append(TriadSet(water_shifts(small), field, missing, average))
    if len(results[0].field) < ENOUGH_WATER:
        raise SystemExit(f"Only {len(results[0].field)} water training trimers have physics, need {ENOUGH_WATER}")
    return results


def pick(data, rows):
    return TriadSet(data.shifts.pick(rows), data.field[rows], data.missing[rows], data.average[rows])
