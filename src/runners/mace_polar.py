"""MACE-POLAR-1 runner. Thin wrapper only: no physics decisions in here.

Needs graph_longrange, which is in .venv-polar and not in .venv. The model file has
to be in the MACE cache folder already. It comes from
https://github.com/ACEsuit/mace-foundations/releases/download/mace_polar_1/MACE-POLAR-1-M.model
"""

import hashlib
from pathlib import Path

import mace
from mace.calculators import mace_polar
from mace.modules.utils import extract_invariant
from mace.tools import torch_tools
from mace.tools.utils import get_cache_dir

from src.runners.mace import EV_TO_KCAL_MOL

VERSIONS = {"medium": "MACE-POLAR-1-M"}
CHARGE = 0  # of every piece
SPIN = 1  # spin multiplicity of every piece: no unpaired electrons


class MacePolarRunner:
    """MACE-POLAR-1 in float64. Energies come out in kcal/mol."""

    def __init__(self, checkpoint: str, device: str = "cpu"):
        self.checkpoint = checkpoint
        self.device = device
        self.name = "mace_polar"
        self.version = VERSIONS[checkpoint]
        self.model_file = Path(get_cache_dir()) / f"{self.version}.model"
        # Given a path, mace_polar loads that file and downloads nothing.
        self.calculator = mace_polar(
            model=str(self.model_file), device=device, default_dtype="float64"
        )
        self.model_sha256 = hashlib.sha256(self.model_file.read_bytes()).hexdigest()
        self.mace_version = mace.__version__

    def _prepare(self, atoms):
        """Copy atoms, and add the charge, spin and (zero) outside electric field."""
        atoms = atoms.copy()
        atoms.info = {"charge": CHARGE, "spin": SPIN, "external_field": [0.0, 0.0, 0.0]}
        return atoms

    def energy(self, atoms) -> float:
        """Total energy in kcal/mol. Does not modify atoms."""
        energy_ev = self.calculator.get_potential_energy(self._prepare(atoms))
        return float(energy_ev) * EV_TO_KCAL_MOL

    def total_charge_and_spin(self, atoms):
        """Sum of the model's atomic charges, and of its atomic spins (0 if all paired)."""
        self.calculator.get_potential_energy(self._prepare(atoms))
        results = self.calculator.results
        return float(results["charges"].sum()), float(results["spins"].sum())

    def descriptors(self, atoms):
        """Rotation-invariant descriptors, one row per atom, in atom order.

        mace refuses get_descriptors for this model, so this takes the same numbers
        itself: the invariant node features of every layer. They come from the local
        part of the model, before its long-range charge step.
        """
        model = self.calculator.models[0]
        irreps = model.products[0].linear.irreps_out
        batch = self.calculator._atoms_to_batch(self._prepare(atoms))
        with torch_tools.default_dtype("float64"):
            features = model(batch.to_dict(), compute_force=False)["node_feats"]
        assert features.shape[1] == irreps.dim * int(model.num_interactions)
        invariant = extract_invariant(
            features,
            num_layers=int(model.num_interactions),
            num_features=irreps.count("0e"),
            l_max=irreps.lmax,
        )
        return invariant.detach().cpu().numpy()
