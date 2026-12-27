import torch

from src.network import CorrectionNetwork

# Atom rows: ABC (9), AB, AC, BC (6 each), A, B, C (3 each) = 36
SIGNS = torch.tensor([1.0] * 9 + [-1.0] * 18 + [1.0] * 9, dtype=torch.float64)


def make_network():
    torch.manual_seed(0)
    mean = torch.zeros(256, dtype=torch.float64)
    std = torch.ones(256, dtype=torch.float64)
    return CorrectionNetwork(mean, std).double()


def test_far_apart_gives_zero():
    a, b, c = torch.randn(3, 3, 256, dtype=torch.float64)
    rows = torch.cat([a, b, c, a, b, a, c, b, c, a, b, c])
    correction = make_network()(rows.unsqueeze(0), SIGNS)
    assert correction.abs().item() < 1e-10


def test_close_together_is_not_zero():
    rows = torch.randn(1, 36, 256, dtype=torch.float64)
    correction = make_network()(rows, SIGNS)
    assert correction.abs().item() > 1e-6
