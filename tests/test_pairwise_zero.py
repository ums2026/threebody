"""Check the splitting and the formula using energies with known answers."""

from pathlib import Path

from ase.calculators.lj import LennardJones
from ase.io import read

from src.decompose import subsystems
from src.threebody import three_body_energy

FILES = sorted(Path("data/3b69/geometries").glob("*.xyz"))


def pairs_only_energies(path):
    """Energies of the seven pieces when only pairs of atoms interact."""
    energies = {}
    for label, piece in subsystems(read(path)).items():
        piece.calc = LennardJones(sigma=1.0, epsilon=1.0, rc=10.0)
        energies[label] = piece.get_potential_energy()
    return energies


def test_pairs_only_gives_zero():
    assert len(FILES) == 69
    for path in FILES:
        assert abs(three_body_energy(pairs_only_energies(path))) < 1e-9, path.name


def test_finds_a_known_three_body_effect():
    energies = pairs_only_energies(FILES[0])
    energies["ABC"] += 0.5
    assert abs(three_body_energy(energies) - 0.5) < 1e-9
