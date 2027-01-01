"""The geometry loaders. Needs .venv, because it recalculates MACE energies."""
import numpy as np
import pytest
from ase import Atoms

from src.decompose import subsystems
from src.geometry_3b69 import load_geometries
from src.geometry_water import load_water_geometries
from src.run_qaqua_mace import LABELS, trimers_in
from src.threebody import three_body_energy
from src.training_data import load_set
from src.training_data_3b69 import load_3b69


@pytest.fixture(scope="module")
def saved_water():
    return load_set("train", limit=200)


@pytest.fixture(scope="module")
def water(saved_water):
    return load_water_geometries(saved_water.trimer_index.tolist())


@pytest.fixture(scope="module")
def new():
    return load_geometries()


def check_trimer(trimer, closest):
    n = len(trimer.elements)
    assert trimer.positions.shape == (n, 3) and trimer.molecule.shape == (n,)
    assert set(trimer.molecule) == {"A", "B", "C"}
    assert set(trimer.elements) <= {"H", "C", "N", "O"}
    distance = np.linalg.norm(trimer.positions[:, None] - trimer.positions[None], axis=-1)
    different = trimer.molecule[:, None] != trimer.molecule[None]
    assert distance[different].min() >= closest


def test_3b69_trimers_are_three_separate_molecules(new):
    assert len(new) == 69
    for trimer in new:
        check_trimer(trimer, closest=1.4)


def test_3b69_ids_and_crystals_match_the_saved_results(new):
    saved = load_3b69()
    assert [trimer.trimer_id for trimer in new] == saved.trimer_id.tolist()
    assert [trimer.crystal for trimer in new] == saved.crystal.tolist()


def test_water_trimers_are_three_whole_waters(saved_water, water):
    assert [trimer.trimer_id for trimer in water] == [str(i) for i in saved_water.trimer_index.tolist()]
    for trimer in water:
        check_trimer(trimer, closest=1.0)  # some real q-AQUA contacts are below 1.4, see DECISIONS.md
        assert trimer.crystal == "water"
        elements = np.array(trimer.elements)
        for name in "ABC":
            mine = trimer.molecule == name
            assert sorted(elements[mine]) == ["H", "H", "O"]
            oxygen = trimer.positions[mine & (elements == "O")]
            hydrogens = trimer.positions[mine & (elements == "H")]
            assert (np.linalg.norm(hydrogens - oxygen, axis=1) < 1.3).all()


def test_sealed_water_trimers_are_refused():
    for name in ("test", "far"):
        with pytest.raises(ValueError):
            load_water_geometries(trimers_in((name,))[:1])


def test_water_trimers_are_the_ones_mace_was_run_on(saved_water, water):
    from src.runners.mace import MaceRunner  # slow import, so only when needed

    runner = MaceRunner("medium")
    for row in (0, 100, 199):
        pieces = subsystems(Atoms(water[row].elements, positions=water[row].positions))
        energy = three_body_energy({label: runner.energy(pieces[label]) for label in LABELS})
        assert energy == pytest.approx(saved_water.mace[row].item(), abs=1e-6)
