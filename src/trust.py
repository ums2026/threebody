"""TRIAD's gate: trust the network on familiar trimers, and fall back to physics on strange ones."""
import torch

REACHES = (0.0, 0.5, 1.0, 2.0, float("inf"))  # times the typical distance to a new kind


def distance(trimers, known):
    """How far each trimer is from the most similar trimer in the training data."""
    return torch.cdist(trimers.double(), known.double()).min(dim=1).values


def gate(far, reach):
    """1 = trust the network fully, 0 = physics only."""
    if reach == 0:
        return torch.zeros_like(far)
    return torch.exp(-0.5 * (far / reach) ** 2)


def choose_reach(far, correction, missing):
    """The reach with the smallest error on kinds the network had not seen.

    Only training kinds are used, each held out in turn. A tie goes to more physics.
    """
    typical = far.median().item()
    options = [0.0 if times == 0 else times * typical for times in REACHES]
    errors = [((gate(far, reach) * correction - missing) ** 2).mean().item() for reach in options]
    best = min(range(len(options)), key=lambda i: (errors[i], i))
    return options[best], REACHES[best]
