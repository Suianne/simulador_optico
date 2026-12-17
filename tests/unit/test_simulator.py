import numpy as np
import pytest

from simulador_optico.application.simulation_result import SimulationResult
from simulador_optico.application.simulator import Simulator
from simulador_optico.components.aperture import Aperture
from simulador_optico.components.lens import ThinLens
from simulador_optico.domain.field import OpticalField
from simulador_optico.domain.optical_path import OpticalPath
from simulador_optico.domain.optical_system import OpticalSystem


@pytest.fixture
def initial_field():
    coordinates = np.linspace(-0.005, 0.005, 101)

    return OpticalField(
        data=np.ones((101, 101), dtype=np.complex128),
        x=coordinates,
        y=coordinates,
        wavelength=632.8e-9,
        z=0.0,
    )


@pytest.fixture
def optical_path():
    system = OpticalSystem(
        elements=(
            ThinLens(focal_length=0.1),
            Aperture(radius=0.002),
        )
    )

    return OpticalPath(
        system=system,
        positions=np.array([0.1, 0.2]),
    )


def test_simulator_returns_simulation_result(
    initial_field,
    optical_path,
):
    result = Simulator().simulate(initial_field, optical_path)

    assert isinstance(result, SimulationResult)
    assert isinstance(result.final_field, OpticalField)
    assert result.initial_field is initial_field
    assert result.field_count == len(optical_path.system) + 1


def test_simulator_propagates_to_last_element(
    initial_field,
    optical_path,
):
    result = Simulator().simulate(initial_field, optical_path)

    assert result.final_field.z == pytest.approx(0.2)


def test_simulator_preserves_field_grid(initial_field, optical_path):
    result = Simulator().simulate(initial_field, optical_path)

    assert np.array_equal(result.final_field.x, initial_field.x)
    assert np.array_equal(result.final_field.y, initial_field.y)
    assert result.final_field.shape == initial_field.shape


def test_simulator_preserves_wavelength(initial_field, optical_path):
    result = Simulator().simulate(initial_field, optical_path)

    assert result.final_field.wavelength == initial_field.wavelength


def test_simulator_applies_aperture(initial_field, optical_path):
    result = Simulator().simulate(initial_field, optical_path)

    assert np.any(result.final_field.intensity > 0)
    assert np.any(result.final_field.intensity == 0)


def test_simulator_accepts_initial_field_after_origin(
    optical_path,
):
    coordinates = np.linspace(-0.005, 0.005, 101)

    field = OpticalField(
        data=np.ones((101, 101), dtype=np.complex128),
        x=coordinates,
        y=coordinates,
        wavelength=632.8e-9,
        z=0.05,
    )

    result = Simulator().simulate(field, optical_path)

    assert result.final_field.z == pytest.approx(0.2)


def test_simulator_rejects_field_after_first_element(
    initial_field,
):
    coordinates = initial_field.x

    field = OpticalField(
        data=initial_field.data,
        x=coordinates,
        y=coordinates,
        wavelength=initial_field.wavelength,
        z=0.15,
    )

    system = OpticalSystem(elements=(ThinLens(focal_length=0.1),))

    path = OpticalPath(
        system=system,
        positions=np.array([0.1]),
    )

    with pytest.raises(ValueError):
        Simulator().simulate(field, path)


def test_simulator_rejects_invalid_field(optical_path):
    with pytest.raises(TypeError):
        Simulator().simulate(object(), optical_path)


def test_simulator_rejects_invalid_path(initial_field):
    with pytest.raises(TypeError):
        Simulator().simulate(initial_field, object())


def test_simulator_records_initial_and_final_fields(
    initial_field,
    optical_path,
):
    result = Simulator().simulate(initial_field, optical_path)

    assert result.field_count == 3
    assert result.initial_field is initial_field
    assert result.final_field.z == pytest.approx(0.2)
