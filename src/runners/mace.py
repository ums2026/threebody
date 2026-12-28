"""MACE runner. Thin wrapper only: no physics decisions in here."""

import hashlib
from pathlib import Path

import mace
from mace.calculators import mace_off
from mace.tools.utils import get_cache_dir

# CODATA 2018: 96.48533212 kJ/mol per eV, and 1 cal = 4.184 J.
# This file is the ONLY place where MACE energies are converted.
EV_TO_KCAL_MOL = 96.48533212 / 4.184

# Checkpoint name -> model file name. mace 0.3.17 downloads the MACE-OFF23 files.
# It does not list MACE-OFF24, so that file has to be in the cache folder already, from
# https://raw.githubusercontent.com/ACEsuit/mace-off/main/mace_off24/MACE-OFF24_medium.model
VERSIONS = {
    "small": "MACE-OFF23_small",
    "medium": "MACE-OFF23_medium",
    "large": "MACE-OFF23_large",
    "off24_medium": "MACE-OFF24_medium",
}


class MaceRunner:
    """MACE-OFF23 or MACE-OFF24 in float64. Energies come out in kcal/mol."""

    def __init__(self, checkpoint: str, device: str = "cpu"):
        if checkpoint not in VERSIONS:
            raise ValueError(f"checkpoint must be one of {tuple(VERSIONS)}, got {checkpoint!r}")
        self.checkpoint = checkpoint
        self.device = device
        self.name = "mace"
        self.version = VERSIONS[checkpoint]
        self.model_file = Path(get_cache_dir()) / f"{self.version}.model"
        # Given a path, mace_off loads that file and downloads nothing.
        source = str(self.model_file) if checkpoint == "off24_medium" else checkpoint
        self.calculator = mace_off(
            model=source, device=device, default_dtype="float64"
        )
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
