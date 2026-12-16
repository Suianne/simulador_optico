import numpy as np
import pytest

from simulador_optico.domain.field import OpticalField
from simulador_optico.physics.propagation.angular_spectrum import (
    propagate_angular_spectrum,
)


@pytest.fixture
def optical_field() -> OpticalField:
    nx = 8
    ny = 6

    dx = 20e-6
    dy = 25e-6

    x = (np.arange(nx) - nx // 2) * dx
    y = (np.arange(ny) - ny // 2) * dy

    rng = np.random.default_rng(42)

    data = rng.standard_normal((ny, nx)) + 1j * rng.standard_normal((ny, nx))

    return OpticalField(
        data=data,
        x=x,
        y=y,
        wavelength=633e-9,
        z=0.2,
    )


def test_zero_distance_preserves_field(optical_field):
    result = propagate_angular_spectrum(
        optical_field,
        distance=0.0,
    )

    np.testing.assert_allclose(
        result.data,
        optical_field.data,
        rtol=1e-12,
        atol=1e-12,
    )


def test_propagation_preserves_shape(optical_field):
    result = propagate_angular_spectrum(
        optical_field,
        distance=0.1,
    )

    assert result.shape == optical_field.shape


def test_propagation_preserves_transverse_coordinates(optical_field):
    result = propagate_angular_spectrum(
        optical_field,
        distance=0.1,
    )

    np.testing.assert_array_equal(result.x, optical_field.x)
    np.testing.assert_array_equal(result.y, optical_field.y)


def test_propagation_preserves_wavelength(optical_field):
    result = propagate_angular_spectrum(
        optical_field,
        distance=0.1,
    )

    assert result.wavelength == optical_field.wavelength


def test_propagation_updates_longitudinal_position(optical_field):
    distance = 0.1

    result = propagate_angular_spectrum(
        optical_field,
        distance=distance,
    )

    assert result.z == pytest.approx(optical_field.z + distance)


def test_propagation_does_not_modify_original_field(optical_field):
    original_data = optical_field.data.copy()

    propagate_angular_spectrum(
        optical_field,
        distance=0.1,
    )

    np.testing.assert_array_equal(
        optical_field.data,
        original_data,
    )


def test_plane_wave_propagates_with_expected_phase():
    nx = 8
    ny = 6

    dx = 20e-6
    dy = 25e-6
    wavelength = 633e-9
    distance = 0.05

    x = (np.arange(nx) - nx // 2) * dx
    y = (np.arange(ny) - ny // 2) * dy

    fx = 1.0 / (nx * dx)
    fy = 1.0 / (ny * dy)

    x_mesh, y_mesh = np.meshgrid(x, y, indexing="xy")

    data = np.exp(2j * np.pi * (fx * x_mesh + fy * y_mesh))

    optical_field = OpticalField(
        data=data,
        x=x,
        y=y,
        wavelength=wavelength,
        z=0.0,
    )

    k = 2.0 * np.pi / wavelength
    kx = 2.0 * np.pi * fx
    ky = 2.0 * np.pi * fy
    kz = np.sqrt(k**2 - kx**2 - ky**2)

    expected = data * np.exp(1j * kz * distance)

    result = propagate_angular_spectrum(
        optical_field,
        distance=distance,
    )

    np.testing.assert_allclose(
        result.data,
        expected,
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.parametrize(
    "distance",
    [-1.0, -1e-3],
)
def test_negative_distance_is_rejected(optical_field, distance):
    with pytest.raises(ValueError):
        propagate_angular_spectrum(optical_field, distance)


@pytest.mark.parametrize(
    "distance",
    [np.nan, np.inf, -np.inf],
)
def test_non_finite_distance_is_rejected(optical_field, distance):
    with pytest.raises(ValueError):
        propagate_angular_spectrum(optical_field, distance)


@pytest.mark.parametrize(
    "distance",
    [True, "0.1", None],
)
def test_non_real_distance_is_rejected(optical_field, distance):
    with pytest.raises(TypeError):
        propagate_angular_spectrum(optical_field, distance)
