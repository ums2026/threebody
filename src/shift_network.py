import torch
from torch import nn


def shift_features(alone, with_b, with_c, with_both):
    """How one atom's MACE description changes when neighbors arrive."""
    change_b = with_b - alone
    change_c = with_c - alone
    extra = with_both - with_b - with_c + alone
    return change_b, change_c, extra


class ShiftNetwork(nn.Module):
    def __init__(self, change_scale, extra_scale, hidden=32, squeezed=16, use_extra=True):
        super().__init__()
        self.register_buffer("change_scale", change_scale)
        self.register_buffer("extra_scale", extra_scale)
        self.use_extra = use_extra
        self.squeeze = nn.Linear(len(change_scale), squeezed, bias=False)
        inputs = 2 * squeezed if use_extra else squeezed
        self.layers = nn.Sequential(
            nn.Linear(inputs, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1, bias=False),
        )

    def forward(self, change_b, change_c, extra):
        b = self.squeeze(change_b / self.change_scale)
        c = self.squeeze(change_c / self.change_scale)
        x = b * c
        if self.use_extra:
            e = self.squeeze(extra / self.extra_scale)
            x = torch.cat([x, e], dim=-1)
        nothing = torch.zeros_like(x[:1, :1])
        energy = self.layers(x) - self.layers(nothing)
        return energy.squeeze(-1).sum(dim=-1)
