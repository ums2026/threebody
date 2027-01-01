import numpy as np
import pytest

from src.dispersion import BOHR, FREE_POLARIZABILITY, HARTREE, atom_c6, three_body_dispersion

ABC = np.array(["A", "B", "C"])
CARBON = np.full(3, FREE_POLARIZABILITY["C"] * BOHR ** 3)  # free carbon, so C6 = 46.6


def energy(positions):
    return three_body_dispersion(["C"] * 3, np.array(positions) * BOHR, CARBON, ABC)


def test_equal_triangle_by_hand():
    """All angles 60 degrees: 1 + 3/8. Sides of 20 bohr, where the switch is fully on."""
    corners = [[0, 0, 0], [20.0, 0, 0], [10.0, 10 * 3 ** 0.5, 0]]
    assert energy(corners) == pytest.approx(HARTREE * 46.6 ** 1.5 * 1.375 / 20.0 ** 9, rel=1e-3)


def test_straight_line_by_hand():
    """Angles 0, 180 and 0 degrees: 1 - 3 = -2. A line gives the opposite sign."""
    assert energy([[0, 0, 0], [20.0, 0, 0], [40.0, 0, 0]]) == pytest.approx(
        -2 * HARTREE * 46.6 ** 1.5 / (20.0 * 20.0 * 40.0) ** 3, rel=1e-3)


def test_switch_weakens_close_atoms():
    side = 5.0
    corners = [[0, 0, 0], [side, 0, 0], [side / 2, side * 3 ** 0.5 / 2, 0]]
    assert 0 < energy(corners) < 0.5 * HARTREE * 46.6 ** 1.5 * 1.375 / side ** 9


def test_benzene_strength_is_realistic():
    """Published C6 for two benzenes: 1723. Its polarizability is about 10.0 cubic angstrom."""
    elements = ["C"] * 6 + ["H"] * 6
    typical = np.array([1.334] * 6 + [0.496] * 6)
    c6 = atom_c6(elements, typical * 10.0 / typical.sum())
    assert np.sqrt(np.outer(c6, c6)).sum() == pytest.approx(1723, rel=0.15)


def test_turning_and_renaming_change_nothing():
    random = np.random.default_rng(0)
    elements = list("OHHCNH")
    positions = random.normal(size=(6, 3)) + np.repeat([[0.0, 0, 0], [4, 0, 0], [1, 4, 0]], 2, axis=0)
    size, molecule = random.uniform(0.5, 1.3, 6), np.repeat(ABC, 2)
    turn, _ = np.linalg.qr(random.normal(size=(3, 3)))
    renamed = np.array([{"A": "C", "B": "A", "C": "B"}[name] for name in molecule])
    first = three_body_dispersion(elements, positions, size, molecule)
    assert abs(first) > 1e-5
    assert three_body_dispersion(elements, positions @ turn.T, size, molecule) == pytest.approx(first, rel=1e-9)
    assert three_body_dispersion(elements, positions, size, renamed) == pytest.approx(first, rel=1e-9)
