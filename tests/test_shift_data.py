import numpy as np
import pytest
import torch

from src.shift_data import match_rows, orders_3b69, scales, shifts_3b69, water_order, water_shifts
from src.training_data import load_set
from src.training_data_3b69 import load_3b69


@pytest.fixture(scope="module")
def new():
    return load_3b69()


@pytest.fixture(scope="module")
def water():
    return load_set("train", limit=500)


def test_wrong_layout_is_refused():
    with pytest.raises(ValueError):
        match_rows(["A", "AB", "AB", "ABC"], [0, 0, 0, 0])


def test_every_row_is_used_once(new):
    assert sorted(water_order().ravel().tolist()) == list(range(36))
    for i, order in enumerate(orders_3b69(new)):
        assert sorted(order.ravel().tolist()) == list(range(int((new.signs[i] != 0).sum())))


def test_extra_adds_up_like_the_three_body_energy(new, water):
    """Adding extra over atoms must equal the signed sum of all the rows."""
    for data, shifts, signs in [(new, shifts_3b69(new), new.signs), (water, water_shifts(water), water.signs)]:
        expected = (data.descriptors * signs[..., None]).sum(dim=1)
        rounding = 1e-4 * data.descriptors.abs().max().item()
        assert torch.allclose(shifts.extra.sum(dim=1), expected, atol=rounding)


def test_atoms_match_better_than_shuffled_atoms(new):
    """An atom alone should look most like the same atom in ABC."""
    right, wrong = [], []
    for i, order in enumerate(orders_3b69(new)):
        alone, both = new.descriptors[i][order[:, 0]], new.descriptors[i][order[:, 3]]
        element = new.element[i][order[:, 0]]
        for atom in range(len(order)):
            others = np.flatnonzero(element == element[atom])
            others = others[others != atom]
            if len(others):
                right.append((alone[atom] - both[atom]).norm().item())
                wrong.append((alone[atom] - both[others]).norm(dim=-1).mean().item())
    print(f"distance to the same atom {np.mean(right):.4f}, to other atoms {np.mean(wrong):.4f}")
    assert np.mean(right) < np.mean(wrong)


def test_scales_are_usable(new, water):
    for scale in scales(water_shifts(water), shifts_3b69(new)):
        assert scale.shape == (256,) and torch.isfinite(scale).all() and (scale > 0).all()
