import pytest
import torch

from src.shift_network import ShiftNetwork, shift_features


def make_network(use_extra):
    torch.manual_seed(0)
    scale = torch.ones(256, dtype=torch.float64)
    return ShiftNetwork(scale, scale, use_extra=use_extra).double()


def random_rows():
    """Four descriptions of the 9 atoms in one water trimer."""
    torch.manual_seed(1)
    return torch.randn(4, 1, 9, 256, dtype=torch.float64)


@pytest.mark.parametrize("use_extra", [True, False])
def test_one_neighbor_far_away_gives_zero(use_extra):
    alone, with_b, _, _ = random_rows()
    features = shift_features(alone, with_b, alone, with_b)
    assert make_network(use_extra)(*features).abs().item() < 1e-10


@pytest.mark.parametrize("use_extra", [True, False])
def test_swapping_neighbors_changes_nothing(use_extra):
    alone, with_b, with_c, with_both = random_rows()
    network = make_network(use_extra)
    first = network(*shift_features(alone, with_b, with_c, with_both))
    second = network(*shift_features(alone, with_c, with_b, with_both))
    assert torch.allclose(first, second, atol=1e-10)


@pytest.mark.parametrize("use_extra", [True, False])
def test_empty_rows_add_nothing(use_extra):
    rows = random_rows()
    padded = torch.cat([rows, torch.zeros(4, 1, 5, 256, dtype=torch.float64)], dim=2)
    network = make_network(use_extra)
    assert torch.allclose(network(*shift_features(*rows)), network(*shift_features(*padded)), atol=1e-10)


@pytest.mark.parametrize("use_extra", [True, False])
def test_close_neighbors_give_an_answer(use_extra):
    assert make_network(use_extra)(*shift_features(*random_rows())).abs().item() > 1e-6
