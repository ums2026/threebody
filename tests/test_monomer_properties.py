import numpy as np
import pytest

from src.monomer_properties import monomer_properties
from src.polarization import three_body_polarization

WATER = np.array([[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]])
DEBYE = 4.80320  # turns e*angstrom into debye


@pytest.fixture(scope="module")
def water():
    return monomer_properties(["O", "H", "H"], WATER, basis="aug-cc-pvdz")


def test_water_matches_experiment(water):
    """Measured: dipole 1.85 debye, polarizability about 1.45 cubic angstrom."""
    assert np.linalg.norm(water["dipole"]) == pytest.approx(1.85, abs=0.06)
    assert water["total_polarizability"] == pytest.approx(1.45, abs=0.15)
    assert water["polarizabilities"].sum() == pytest.approx(water["total_polarizability"])


def test_fitted_charges_and_dipoles_copy_the_molecule(water):
    rebuilt = DEBYE * (water["charges"] @ WATER + water["dipoles"].sum(axis=0))
    assert abs(water["charges"].sum()) < 1e-9
    assert water["fit_error"] < 0.06
    assert rebuilt == pytest.approx(water["dipole"], abs=0.03)


def test_oxygen_holds_most_of_the_polarizability(water):
    """Water's electrons sit mainly on oxygen. The two hydrogens must match."""
    oxygen, first, second = water["polarizabilities"]
    assert oxygen > 0.6 * water["total_polarizability"]
    assert first == pytest.approx(second, abs=0.01)


def test_three_waters_match_a_full_quantum_calculation(water):
    """A ring of three waters, 4 angstroms apart. Hartree-Fock gives -0.112 kcal/mol."""
    corners = np.array([[0.0, 0, 0], [4.0, 0, 0], [2.0, 2.0 * 3 ** 0.5, 0]])
    to_oh = (WATER[1] - WATER[0]) / np.linalg.norm(WATER[1] - WATER[0])
    normal = np.array([1.0, 0, 0])
    frame = np.stack([to_oh, normal, np.cross(to_oh, normal)])
    positions, dipoles = [], []
    for i, up in enumerate([1, 1, -1]):  # one hydrogen points at the next oxygen
        ahead = (corners[(i + 1) % 3] - corners[i]) / 4.0
        side = np.array([0, 0, 1.0]) * up
        across = np.cross(ahead, side)
        # Put the molecule's plane upright: its normal lies in the plane of the ring.
        turn = frame.T @ np.stack([ahead, -across, side])
        if ((WATER[2] - WATER[0]) @ turn)[2] * up < 0:
            turn = frame.T @ np.stack([ahead, across, -side])
        assert np.linalg.det(turn) == pytest.approx(1.0)
        positions.append((WATER - WATER[0]) @ turn + corners[i])
        dipoles.append(water["dipoles"] @ turn)
    energy = three_body_polarization(np.concatenate(positions), np.tile(water["charges"], 3),
                                     np.concatenate(dipoles), np.tile(water["polarizabilities"], 3),
                                     np.repeat(list("ABC"), 3))
    assert energy == pytest.approx(-0.112, abs=0.02)


def test_turned_molecule_gives_turned_dipole(water):
    turn, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))
    turned = monomer_properties(["O", "H", "H"], WATER @ turn.T + 3.0, basis="aug-cc-pvdz")
    assert turned["dipole"] == pytest.approx(turn @ water["dipole"], abs=0.005)
    assert turned["polarizabilities"] == pytest.approx(water["polarizabilities"], abs=0.02)
    assert turned["total_polarizability"] == pytest.approx(water["total_polarizability"], rel=0.005)
