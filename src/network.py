import torch
from torch import nn


class CorrectionNetwork(nn.Module):
    def __init__(self, mean, std, hidden=64):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)
        self.atom_energy = nn.Sequential(
            nn.Linear(len(mean), hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, descriptors, signs):
        x = (descriptors - self.mean) / self.std
        energies = self.atom_energy(x).squeeze(-1)
        return (energies * signs).sum(dim=-1)
