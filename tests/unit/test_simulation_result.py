import numpy as np
import pytest

from simulador_optico.application.simulation_result import SimulationResult
from simulador_optico.domain.field import OpticalField


@pytest.fixture
def optical_field():
    coordinates = np.linspace(-0.005, 0.005, 101)

    return OpticalField(
        data=np.ones((101, 101), dtype=np.complex128),
        x=coordinates,
        y=coordinates,
        wavelength=632.8e-9,
        z=0.0,
    )


@pytest.fixture
def field_history(optical_field):
    second_field = OpticalField(
        data=optical_field.data * 2.0,
        x=optical_field.x,
        y=optical_field.y,
        wavelength=optical_field.wavelength,
        z=0.1,
    )

    third_field = OpticalField(
        data=optical_field.data * 3.0,
        x=optical_field.x,
        y=optical_field.y,
        wavelength=optical_field.wavelength,
        z=0.2,
    )

    return (optical_field, second_field, third_field)


def test_result_stores_field_history(field_history):
    result = SimulationResult(field_history=field_history)

    assert result.field_history == field_history


def test_result_returns_initial_field(field_history):
    result = SimulationResult(field_history=field_history)

    assert result.initial_field is field_history[0]


def test_result_returns_final_field(field_history):
    result = SimulationResult(field_history=field_history)

    assert result.final_field is field_history[-1]


def test_result_counts_fields(field_history):
    result = SimulationResult(field_history=field_history)

    assert result.field_count == 3


def test_result_preserves_field_order(field_history):
    result = SimulationResult(field_history=field_history)

    assert result.field_history[0].z == 0.0
    assert result.field_history[1].z == 0.1
    assert result.field_history[2].z == 0.2


def test_result_rejects_empty_history():
    with pytest.raises(ValueError):
        SimulationResult(field_history=())


def test_result_rejects_invalid_field():
    with pytest.raises(TypeError):
        SimulationResult(field_history=(object(),))


def test_result_converts_history_to_tuple(field_history):
    mutable_history = list(field_history)

    result = SimulationResult(
        field_history=mutable_history,
    )

    assert isinstance(result.field_history, tuple)
    assert result.field_history == field_history


def test_result_history_is_immutable(field_history):
    result = SimulationResult(field_history=field_history)

    with pytest.raises(AttributeError):
        result.field_history.append(field_history[0])
