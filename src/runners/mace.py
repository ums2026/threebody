"""MACE runner. Thin wrapper only: no physics decisions in here."""

import hashlib
from pathlib import Path

import mace
from mace.calculators import mace_off
from mace.tools.utils import get_cache_dir

# CODATA 2018: 96.48533212 kJ/mol per eV, and 1 cal = 4.184 J.
# This file is the ONLY place where MACE energies are converted.
EV_TO_KCAL_MOL = 96.48533212 / 4.184

SIZES = ("small", "medium", "large")


class MaceRunner:
    """MACE-OFF23 in float64. Energies come out in kcal/mol."""

    def __init__(self, checkpoint: str, device: str = "cpu"):
        if checkpoint not in SIZES:
            raise ValueError(f"checkpoint must be one of {SIZES}, got {checkpoint!r}")
        self.checkpoint = checkpoint
        self.device = device
        self.name = "mace"
        self.version = f"MACE-OFF23_{checkpoint}"
        self.calculator = mace_off(
            model=checkpoint, device=device, default_dtype="float64"
        )
        # mace_off loads this file, after downloading it if it was missing.
        self.model_file = Path(get_cache_dir()) / f"{self.version}.model"
        self.model_sha256 = hashlib.sha256(self.model_file.read_bytes()).hexdigest()
        self.mace_version = mace.__version__

    def energy(self, atoms) -> float:
        """Total energy in kcal/mol. Does not modify atoms."""
        energy_ev = self.calculator.get_potential_energy(atoms)
        return float(energy_ev) * EV_TO_KCAL_MOL

    def descriptors(self, atoms):
        """Rotation-invariant descriptors, one row per atom, in atom order.

        Extra method, not part of the Runner interface.
        """
        return self.calculator.get_descriptors(atoms, invariants_only=True)
