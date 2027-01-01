import torch

from src.trust import choose_reach, distance, gate


def test_distance_to_the_most_similar_trimer():
    known = torch.tensor([[0.0, 0.0], [3.0, 4.0]])
    assert torch.allclose(distance(torch.tensor([[0.0, 0.0], [0.0, 1.0], [6.0, 8.0]]), known),
                          torch.tensor([0.0, 1.0, 5.0], dtype=torch.float64))


def test_gate_goes_from_one_to_zero():
    far = torch.tensor([0.0, 1.0, 100.0])
    assert torch.allclose(gate(far, 1.0), torch.tensor([1.0, 0.6065, 0.0]), atol=1e-4)
    assert (gate(far, 0.0) == 0).all()
    assert (gate(far, float("inf")) == 1).all()


def test_useless_network_is_switched_off_and_a_perfect_one_is_trusted():
    random = torch.Generator().manual_seed(0)
    missing = torch.randn(48, generator=random)
    far = 1 + torch.rand(48, generator=random)
    assert choose_reach(far, -missing, missing)[0] == 0.0
    assert choose_reach(far, missing, missing)[0] == float("inf")


def test_reach_is_limited_when_only_near_trimers_are_right():
    far = torch.cat([torch.full((20,), 0.2), torch.full((21,), 3.0)])
    missing = torch.ones(41)
    correction = torch.where(far < 1, 1.0, -1.0)
    reach, _ = choose_reach(far, correction, missing)
    assert 0 < reach < float("inf")
