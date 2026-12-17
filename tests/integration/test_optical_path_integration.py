import numpy as np

from simulador_optico.components.aperture import Aperture
from simulador_optico.components.lens import ThinLens
from simulador_optico.domain.optical_path import OpticalPath
from simulador_optico.domain.optical_system import OpticalSystem


def test_optical_path_preserves_system_order():
    lens = ThinLens(focal_length=0.1)
    aperture = Aperture(radius=0.005)
    second_lens = ThinLens(focal_length=0.2)

    system = OpticalSystem(elements=(lens, aperture, second_lens))

    path = OpticalPath(
        system=system,
        positions=np.array([0.1, 0.3, 0.5]),
    )

    assert path.system[0] is lens
    assert path.system[1] is aperture
    assert path.system[2] is second_lens


def test_optical_path_represents_physical_distances():
    system = OpticalSystem(
        elements=(
            ThinLens(focal_length=0.1),
            Aperture(radius=0.005),
            ThinLens(focal_length=0.2),
        )
    )

    path = OpticalPath(
        system=system,
        positions=np.array([0.1, 0.3, 0.5]),
    )

    assert np.allclose(path.distances, [0.2, 0.2])
    assert np.isclose(np.sum(path.distances), 0.4)


def test_optical_path_does_not_modify_component_positions():
    lens = ThinLens(focal_length=0.1)

    system = OpticalSystem(elements=(lens,))

    path = OpticalPath(
        system=system,
        positions=np.array([0.25]),
    )

    assert path.position_of(0) == 0.25
    assert not hasattr(lens, "z")
