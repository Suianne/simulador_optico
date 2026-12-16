import numpy as np
import pytest

from simulador_optico.domain.field import OpticalField
from simulador_optico.physics.operators.aperture import (
    aperture_transmission,
)


@pytest.fixture
def optical_field() -> OpticalField:
    axis = np.linspace(-2e-3, 2e-3, 5)
    data = np.ones((5, 5), dtype=np.complex128)

    return OpticalField(
        data=data,
        x=axis,
        y=axis,
        wavelength=633e-9,
        z=0.0,
    )


def test_transmission_has_correct_shape(optical_field):
    transmission = aperture_transmission(
        optical_field,
        radius=1e-3,
    )

    assert transmission.shape == optical_field.shape


def test_transmission_is_binary(optical_field):
    transmission = aperture_transmission(
        optical_field,
        radius=1e-3,
    )

    assert set(np.unique(transmission)).issubset({0.0, 1.0})


def test_center_is_inside_aperture(optical_field):
    transmission = aperture_transmission(
        optical_field,
        radius=1e-3,
    )

    assert transmission[2, 2] == 1.0


def test_points_outside_aperture_are_blocked(optical_field):
    transmission = aperture_transmission(
        optical_field,
        radius=1e-3,
    )

    assert transmission[0, 0] == 0.0
    assert transmission[0, 4] == 0.0
    assert transmission[4, 0] == 0.0
    assert transmission[4, 4] == 0.0


def test_displaced_aperture_center(optical_field):
    transmission = aperture_transmission(
        optical_field,
        radius=0.5e-3,
        center_x=1e-3,
        center_y=0.0,
    )

    assert transmission[2, 3] == 1.0
    assert transmission[2, 2] == 0.0


@pytest.mark.parametrize("radius", [0.0, -1.0, -1e-3])
def test_invalid_radius_is_rejected(optical_field, radius):
    with pytest.raises(ValueError):
        aperture_transmission(optical_field, radius)


@pytest.mark.parametrize(
    "parameters",
    [
        {"radius": np.nan},
        {"center_x": np.inf},
        {"center_y": np.nan},
    ],
)
def test_non_finite_parameters_are_rejected(
    optical_field,
    parameters,
):
    with pytest.raises(ValueError):
        aperture_transmission(
            optical_field,
            radius=parameters.get("radius", 1e-3),
            center_x=parameters.get("center_x", 0.0),
            center_y=parameters.get("center_y", 0.0),
        )


@pytest.mark.parametrize(
    "parameter",
    [
        {"radius": True},
        {"center_x": "0"},
        {"center_y": None},
    ],
)
def test_non_real_parameters_are_rejected(optical_field, parameter):
    with pytest.raises(TypeError):
        aperture_transmission(
            optical_field,
            radius=1e-3,
            **parameter,
        )
