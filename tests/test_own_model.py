import math

import pytest
import torch

from src.own_model import GraphNetwork, distances, fade

WATER = [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]]


def trimer(shift_c=(1.2, 2.9, 0.5)):
    """Three waters: elements, positions in angstrom, and which molecule each atom is in."""
    water = torch.tensor(WATER, dtype=torch.float64)
    shifts = torch.tensor([[0.0, 0.0, 0.0], [2.9, 0.4, 0.8], list(shift_c)], dtype=torch.float64)
    positions = torch.cat([water + shift for shift in shifts])[None]
    elements = torch.tensor([[8, 1, 1] * 3])
    molecule = torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2, 2]])
    return elements, positions, molecule


@pytest.fixture
def network():
    torch.manual_seed(0)
    return GraphNetwork().double()


def test_distance_by_hand():
    positions = torch.tensor([[[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]]])
    assert distances(positions).tolist() == [[[0.0, 5.0], [5.0, 0.0]]]


def test_fade_goes_smoothly_to_zero():
    faded = fade(torch.tensor([0.0, 3.0, 6.0, 9.0]), 6.0)
    assert torch.allclose(faded, torch.tensor([1.0, 0.5, 0.0, 0.0]), atol=1e-6)


def test_close_molecules_give_an_answer(network):
    assert network(*trimer()).abs().item() > 1e-6


def test_a_far_away_molecule_gives_zero(network):
    assert network(*trimer(shift_c=(100.0, 0.0, 0.0))).abs().item() < 1e-10


def test_moving_and_turning_change_nothing(network):
    elements, positions, molecule = trimer()
    c, s = math.cos(0.7), math.sin(0.7)
    turn = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    moved = positions @ turn.T + 7.0
    assert torch.allclose(network(elements, positions, molecule), network(elements, moved, molecule), atol=1e-10)


def test_renaming_molecules_changes_nothing(network):
    elements, positions, molecule = trimer()
    renamed = (molecule + 1) % 3
    assert torch.allclose(network(elements, positions, molecule), network(elements, positions, renamed), atol=1e-10)


def test_swapping_two_hydrogens_changes_nothing(network):
    elements, positions, molecule = trimer()
    order = [0, 2, 1, 3, 4, 5, 6, 7, 8]
    assert torch.allclose(network(elements, positions, molecule), network(elements, positions[:, order], molecule), atol=1e-10)
