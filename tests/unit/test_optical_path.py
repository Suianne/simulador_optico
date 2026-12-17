import numpy as np
import pytest

from simulador_optico.components.aperture import Aperture
from simulador_optico.components.lens import ThinLens
from simulador_optico.domain.optical_path import OpticalPath
from simulador_optico.domain.optical_system import OpticalSystem


@pytest.fixture
def system():
    return OpticalSystem(
        elements=(
            ThinLens(focal_length=0.1),
            Aperture(radius=0.005),
            ThinLens(focal_length=0.2),
        )
    )


def test_path_stores_positions(system):
    path = OpticalPath(
        system=system,
        positions=np.array([0.1, 0.3, 0.5]),
    )

    assert np.array_equal(path.positions, [0.1, 0.3, 0.5])


def test_path_calculates_distances(system):
    path = OpticalPath(
        system=system,
        positions=np.array([0.1, 0.3, 0.5]),
    )

    assert np.allclose(path.distances, [0.2, 0.2])


def test_path_returns_element_position(system):
    path = OpticalPath(
        system=system,
        positions=np.array([0.1, 0.3, 0.5]),
    )

    assert path.position_of(1) == pytest.approx(0.3)


def test_positions_are_immutable(system):
    path = OpticalPath(
        system=system,
        positions=np.array([0.1, 0.3, 0.5]),
    )

    with pytest.raises(ValueError):
        path.positions[0] = 0.2


@pytest.mark.parametrize(
    "positions",
    [
        np.array([0.1, 0.3]),
        np.array([0.1, 0.3, 0.5, 0.7]),
        np.array([0.1, 0.1, 0.5]),
        np.array([0.3, 0.2, 0.5]),
        np.array([-0.1, 0.3, 0.5]),
        np.array([0.1, np.nan, 0.5]),
        np.array([0.1, np.inf, 0.5]),
    ],
)
def test_invalid_positions_are_rejected(system, positions):
    with pytest.raises(ValueError):
        OpticalPath(system=system, positions=positions)


def test_positions_must_be_one_dimensional(system):
    with pytest.raises(ValueError):
        OpticalPath(
            system=system,
            positions=np.array([[0.1, 0.3, 0.5]]),
        )


def test_system_must_be_optical_system():
    with pytest.raises(TypeError):
        OpticalPath(
            system=object(),
            positions=np.array([0.1]),
        )
