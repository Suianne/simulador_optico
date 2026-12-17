import numpy as np

from simulador_optico.application.simulator import Simulator
from simulador_optico.components.aperture import Aperture
from simulador_optico.components.lens import ThinLens
from simulador_optico.domain.field import OpticalField
from simulador_optico.domain.optical_path import OpticalPath
from simulador_optico.domain.optical_system import OpticalSystem
from simulador_optico.physics.propagation.angular_spectrum import (
    propagate_angular_spectrum,
)


def create_initial_field():
    coordinates = np.linspace(-0.005, 0.005, 101)

    return OpticalField(
        data=np.ones((101, 101), dtype=np.complex128),
        x=coordinates,
        y=coordinates,
        wavelength=632.8e-9,
        z=0.0,
    )


def test_simulator_matches_manual_sequential_execution():
    initial_field = create_initial_field()

    lens = ThinLens(focal_length=0.1)
    aperture = Aperture(radius=0.002)

    system = OpticalSystem(elements=(lens, aperture))

    path = OpticalPath(
        system=system,
        positions=np.array([0.1, 0.2]),
    )

    simulator_result = Simulator().simulate(
        initial_field,
        path,
    )

    # Execução manual de referência.
    manual_field = propagate_angular_spectrum(
        initial_field,
        0.1,
    )

    manual_field = lens.apply(manual_field)

    manual_field = propagate_angular_spectrum(
        manual_field,
        0.1,
    )

    manual_field = aperture.apply(manual_field)

    assert np.allclose(
        simulator_result.final_field.data,
        manual_field.data,
        rtol=1e-10,
        atol=1e-12,
    )

    assert simulator_result.final_field.z == manual_field.z


def test_simulator_preserves_spatial_grid():
    initial_field = create_initial_field()

    system = OpticalSystem(
        elements=(
            ThinLens(focal_length=0.1),
            Aperture(radius=0.002),
        )
    )

    path = OpticalPath(
        system=system,
        positions=np.array([0.1, 0.2]),
    )

    result = Simulator().simulate(initial_field, path)

    assert np.array_equal(result.final_field.x, initial_field.x)
    assert np.array_equal(result.final_field.y, initial_field.y)
    assert result.final_field.shape == initial_field.shape


def test_simulator_produces_expected_aperture_region():
    initial_field = create_initial_field()

    aperture = Aperture(radius=0.002)

    system = OpticalSystem(elements=(aperture,))

    path = OpticalPath(
        system=system,
        positions=np.array([0.1]),
    )

    result = Simulator().simulate(initial_field, path)
    simulated_field = result.final_field

    expected_field = aperture.apply(propagate_angular_spectrum(initial_field, 0.1))

    assert np.allclose(
        simulated_field.data,
        expected_field.data,
        rtol=1e-10,
        atol=1e-12,
    )

    assert np.any(simulated_field.intensity > 0)
    assert np.any(simulated_field.intensity == 0)
