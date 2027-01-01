import numpy as np
import pytest

from src.polarization import COULOMB, polarization_energy, three_body_polarization

TINY = 1e-9  # almost no polarizability
WATER = np.array([[0.0, 0.0, 0.0], [0.7572, 0.5865, 0.0], [-0.7572, 0.5865, 0.0]])


def three_waters(shift=0.0):
    """Three water-like molecules. The third is moved away by shift."""
    positions = np.concatenate([WATER, WATER + [2.9, 0.4, 0.3], WATER + [1.2, 2.8 + shift, 0.5]])
    charges = np.tile([-0.8, 0.4, 0.4], 3)
    dipoles = np.random.default_rng(0).normal(0, 0.05, (9, 3))
    polarizabilities = np.tile([0.84, 0.50, 0.50], 3)
    return positions, charges, dipoles, polarizabilities, np.repeat(list("ABC"), 3)


def test_one_charge_near_one_atom():
    """By hand: a charge q at distance r gives -1/2 * a * q^2 / r^4."""
    positions = np.array([[0.0, 0, 0], [5.0, 0, 0]])
    energy = polarization_energy(positions, np.array([0.0, 1.0]), np.zeros((2, 3)),
                                 np.array([2.0, TINY]), np.array(["A", "B"]))
    assert energy == pytest.approx(-0.5 * COULOMB * 2.0 / 5.0 ** 4, rel=1e-6)


@pytest.mark.parametrize("place, share", [([-5.0, 0, 0], +1.0), ([4.0, 3.0, 0], -0.8)])
def test_two_charges_near_one_atom(place, share):
    """Pulls from opposite sides cancel. Pulls from nearly the same side add up."""
    positions = np.array([[0.0, 0, 0], [5.0, 0, 0], place])
    energy = three_body_polarization(positions, np.array([0.0, 1.0, 1.0]), np.zeros((3, 3)),
                                     np.array([2.0, TINY, TINY]), np.array(["A", "B", "C"]))
    assert energy == pytest.approx(share * COULOMB * 2.0 / 5.0 ** 4, rel=1e-6)


def test_two_charged_atoms_pull_on_each_other():
    """By hand: -a * q^2 / r^4, reduced by 1 + 2a / r^3 because the shifts oppose each other."""
    energy = polarization_energy(np.array([[0.0, 0, 0], [5.0, 0, 0]]), np.ones(2), np.zeros((2, 3)),
                                 np.ones(2), np.array(["A", "B"]))
    assert energy == pytest.approx(-COULOMB / 5.0 ** 4 / (1 + 2 / 5.0 ** 3), rel=1e-6)


def test_dipole_acts_like_two_close_charges():
    dipole, gap = np.array([0.3, -0.2, 0.5]), 1e-3
    centers = np.array([[0.0, 0, 0], [5.0, 1, 0], [1.0, 4, 3]])
    one = three_body_polarization(centers, np.array([0.0, 1.0, 0.0]), np.array([[0, 0, 0], [0, 0, 0], dipole]),
                                  np.array([2.0, TINY, TINY]), np.array(["A", "B", "C"]))
    positions = np.array([centers[0], centers[1], centers[2] + gap * dipole / 2, centers[2] - gap * dipole / 2])
    two = three_body_polarization(positions, np.array([0.0, 1.0, 1 / gap, -1 / gap]), np.zeros((4, 3)),
                                  np.array([2.0, TINY, TINY, TINY]), np.array(["A", "B", "C", "C"]))
    assert one == pytest.approx(two, rel=1e-4)


def test_no_polarizability_means_no_energy():
    positions, charges, dipoles, _, molecule = three_waters()
    assert abs(three_body_polarization(positions, charges, dipoles, np.full(9, TINY), molecule)) < 1e-6


def test_far_away_molecule_gives_zero():
    near = three_body_polarization(*three_waters())
    far = three_body_polarization(*three_waters(shift=200.0))
    assert abs(near) > 0.1 and abs(far) < 1e-3


def test_turning_and_renaming_change_nothing():
    positions, charges, dipoles, polarizabilities, molecule = three_waters()
    turn, _ = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))
    renamed = np.array([{"A": "C", "B": "A", "C": "B"}[name] for name in molecule])
    first = three_body_polarization(positions, charges, dipoles, polarizabilities, molecule)
    turned = three_body_polarization(positions @ turn.T, charges, dipoles @ turn.T, polarizabilities, molecule)
    other = three_body_polarization(positions, charges, dipoles, polarizabilities, renamed)
    assert turned == pytest.approx(first, abs=1e-9)
    assert other == pytest.approx(first, abs=1e-9)


def test_atom_with_exactly_zero_polarizability():
    """Zero must give the same answer as almost zero, and never NaN."""
    positions, charges, dipoles, polarizabilities, molecule = three_waters()
    zero, tiny = polarizabilities.copy(), polarizabilities.copy()
    zero[[1, 2, 3]] = 0.0  # two hydrogens in one molecule and an oxygen in another
    tiny[[1, 2, 3]] = 1e-7
    exact = three_body_polarization(positions, charges, dipoles, zero, molecule)
    assert np.isfinite(exact) and abs(exact) > 0.01
    assert exact == pytest.approx(three_body_polarization(positions, charges, dipoles, tiny, molecule), rel=1e-4)
