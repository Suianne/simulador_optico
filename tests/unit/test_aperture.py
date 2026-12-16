import numpy as np
import pytest

from simulador_optico.components.aperture import Aperture
from simulador_optico.domain.field import OpticalField
from simulador_optico.domain.optical_element import OpticalElement


@pytest.fixture
def optical_field() -> OpticalField:
    axis = np.linspace(-2e-3, 2e-3, 5)
    data = np.full((5, 5), 2.0 + 3.0j, dtype=np.complex128)

    return OpticalField(
        data=data,
        x=axis,
        y=axis,
        wavelength=633e-9,
        z=0.5,
    )


def test_aperture_inherits_optical_element():
    aperture = Aperture(radius=1e-3)

    assert isinstance(aperture, OpticalElement)


def test_aperture_preserves_field_inside(optical_field):
    aperture = Aperture(radius=1e-3)

    result = aperture.apply(optical_field)

    np.testing.assert_array_equal(
        result.data[2, 2],
        optical_field.data[2, 2],
    )


def test_aperture_blocks_field_outside(optical_field):
    aperture = Aperture(radius=1e-3)

    result = aperture.apply(optical_field)

    assert result.data[0, 0] == 0.0
    assert result.data[4, 4] == 0.0


def test_aperture_preserves_phase_inside(optical_field):
    aperture = Aperture(radius=1e-3)

    result = aperture.apply(optical_field)

    np.testing.assert_allclose(
        np.angle(result.data[2, 2]),
        np.angle(optical_field.data[2, 2]),
    )


def test_aperture_preserves_intensity_inside(optical_field):
    aperture = Aperture(radius=1e-3)

    result = aperture.apply(optical_field)

    np.testing.assert_allclose(
        result.intensity[2, 2],
        optical_field.intensity[2, 2],
    )


def test_aperture_preserves_field_metadata(optical_field):
    aperture = Aperture(radius=1e-3)

    result = aperture.apply(optical_field)

    np.testing.assert_array_equal(result.x, optical_field.x)
    np.testing.assert_array_equal(result.y, optical_field.y)
    assert result.wavelength == optical_field.wavelength
    assert result.z == optical_field.z


def test_aperture_does_not_modify_original_field(optical_field):
    original_data = optical_field.data.copy()

    aperture = Aperture(radius=1e-3)
    aperture.apply(optical_field)

    np.testing.assert_array_equal(
        optical_field.data,
        original_data,
    )


def test_displaced_aperture_transmits_correct_region(optical_field):
    aperture = Aperture(
        radius=0.5e-3,
        center_x=1e-3,
    )

    result = aperture.apply(optical_field)

    assert result.data[2, 3] != 0.0
    assert result.data[2, 2] == 0.0


@pytest.mark.parametrize("radius", [0.0, -1e-3])
def test_invalid_radius_is_rejected(radius):
    with pytest.raises(ValueError):
        Aperture(radius=radius)


@pytest.mark.parametrize(
    "parameters",
    [
        {"radius": np.nan},
        {"radius": 1e-3, "center_x": np.inf},
        {"radius": 1e-3, "center_y": np.nan},
    ],
)
def test_non_finite_parameters_are_rejected(parameters):
    with pytest.raises(ValueError):
        Aperture(**parameters)
