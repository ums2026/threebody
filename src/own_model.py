"""A small graph neural network for three-body energies. Atoms only see distances."""
import math

import torch
from torch import nn

# E3 = ABC - (AB + AC + BC) + (A + B + C)
PIECES = [((0, 1, 2), 1), ((0, 1), -1), ((0, 2), -1), ((1, 2), -1), ((0,), 1), ((1,), 1), ((2,), 1)]


def distances(positions):
    """How far apart every pair of atoms is. (trimers, atoms, 3) -> (trimers, atoms, atoms)"""
    diff = positions[:, None, :, :] - positions[:, :, None, :]
    return diff.norm(dim=-1)


def fade(distance, cutoff):
    """How much a message counts: 1 when close, sliding smoothly to 0 at the cutoff."""
    return 0.5 * (torch.cos(math.pi * distance / cutoff) + 1) * (distance < cutoff)


class GraphNetwork(nn.Module):
    def __init__(self, hidden=48, rounds=3, cutoff=6.0, waves=16):
        super().__init__()
        self.cutoff = cutoff
        self.register_buffer("frequency", torch.arange(1, waves + 1) * math.pi / cutoff)
        self.start = nn.Embedding(10, hidden)  # one list of numbers per element
        # No bias here, so a message is exactly zero past the cutoff.
        self.by_distance = nn.ModuleList(nn.Linear(waves, hidden, bias=False) for _ in range(rounds))
        self.message = nn.ModuleList(nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU()) for _ in range(rounds))
        self.update = nn.ModuleList(
            nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(rounds)
        )
        self.energy = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def describe(self, distance):
        """Turn each distance into several waves, faded out toward the cutoff."""
        safe = distance.clamp(min=1e-6)[..., None]
        return torch.sin(self.frequency * safe) / safe * fade(distance, self.cutoff)[..., None]

    def piece_energy(self, elements, described, present):
        """Energy of the atoms that are present. Only present atoms talk to each other."""
        others = ~torch.eye(elements.shape[1], dtype=torch.bool, device=elements.device)
        talks = present[:, :, None] & present[:, None, :] & others
        described = described * talks[..., None]
        atom = self.start(elements)
        for by_distance, message, update in zip(self.by_distance, self.message, self.update):
            heard = (by_distance(described) * message(atom)[:, None, :, :]).sum(dim=2)
            atom = atom + update(torch.cat([atom, heard], dim=-1))
        return (self.energy(atom).squeeze(-1) * present).sum(dim=1)

    def forward(self, elements, positions, molecule):
        """elements and molecule: (trimers, atoms). molecule is 0, 1 or 2 for A, B or C."""
        described = self.describe(distances(positions))
        total = 0
        for names, sign in PIECES:
            present = torch.isin(molecule, torch.tensor(names, device=molecule.device))
            total = total + sign * self.piece_energy(elements, described, present)
        return total
