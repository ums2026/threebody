import numpy as np
import pytest

from src.exchange import frozen_energy, frozen_orbitals, three_body_exchange

ABC = np.array(["A", "B", "C"])
WATER = np.array([[0.0, 0.0, 0.0], [0.7572, 0.5865, 0.0], [-0.7572, 0.5865, 0.0]])


def triangle(side):
    return np.array([[0, 0, 0], [side, 0, 0], [side / 2, side * 3 ** 0.5 / 2, 0]])


def test_one_helium_atom_has_the_known_energy():
    """The Hartree-Fock energy of helium is -2.8617 hartree in any textbook."""
    helium = ["He"], np.zeros((1, 3))
    energy = frozen_energy(*helium, [frozen_orbitals(*helium, "def2-tzvp")], "def2-tzvp")
    assert energy == pytest.approx(-2.8617, abs=0.003)


def test_close_helium_atoms_attract_and_far_ones_do_not():
    """Published work finds three-body exchange is negative for a tight triangle of helium."""
    close = three_body_exchange(["He"] * 3, triangle(2.0), ABC, basis="def2-tzvp")
    far = three_body_exchange(["He"] * 3, triangle(8.0), ABC, basis="def2-tzvp")
    assert close < -0.01
    assert abs(far) < 1e-3


def test_renaming_and_turning_change_nothing():
    positions = np.concatenate([WATER, WATER + [2.9, 0.4, 0.8], WATER + [1.2, 2.9, 0.5]])
    elements, molecule = list("OHH") * 3, np.repeat(ABC, 3)
    turn, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))
    renamed = np.array([{"A": "C", "B": "A", "C": "B"}[name] for name in molecule])
    first = three_body_exchange(elements, positions, molecule)
    assert abs(first) > 0.02
    assert three_body_exchange(elements, positions, renamed) == pytest.approx(first, abs=1e-5)
    assert three_body_exchange(elements, positions @ turn.T, molecule) == pytest.approx(first, abs=1e-5)
