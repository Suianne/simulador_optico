"""Validação física do propagador pelo método do espectro angular."""

import numpy as np
import pytest

from simulador_optico.components.aperture import Aperture
from simulador_optico.domain.field import OpticalField
from simulador_optico.physics.propagation.angular_spectrum import (
    propagate_angular_spectrum,
)

WAVELENGTH = 633e-9
INITIAL_BEAM_RADIUS = 0.5e-3
GRID_SIZE = 256
SPACING = 20e-6

APERTURE_GRID_SIZE = 257
APERTURE_SPACING = 10e-6
APERTURE_RADIUS = 0.5e-3
APERTURE_DISTANCE = 0.1


@pytest.fixture
def gaussian_field() -> OpticalField:
    """Cria um feixe gaussiano no plano inicial."""
    x = (np.arange(GRID_SIZE) - GRID_SIZE // 2) * SPACING

    y = (np.arange(GRID_SIZE) - GRID_SIZE // 2) * SPACING

    x_mesh, y_mesh = np.meshgrid(x, y, indexing="xy")

    radius_squared = x_mesh**2 + y_mesh**2

    amplitude = np.exp(-radius_squared / INITIAL_BEAM_RADIUS**2)

    return OpticalField(
        data=amplitude.astype(np.complex128),
        x=x,
        y=y,
        wavelength=WAVELENGTH,
        z=0.0,
    )


def calculate_beam_radius(field: OpticalField) -> float:
    """Calcula o raio gaussiano pelo segundo momento da intensidade."""
    intensity = field.intensity

    x_mesh, y_mesh = field.grid.mesh

    total_intensity = np.sum(intensity)

    mean_x = np.sum(intensity * x_mesh) / total_intensity
    mean_y = np.sum(intensity * y_mesh) / total_intensity

    variance_x = np.sum(intensity * (x_mesh - mean_x) ** 2) / total_intensity

    variance_y = np.sum(intensity * (y_mesh - mean_y) ** 2) / total_intensity

    # Para um feixe gaussiano circular:
    # sigma_x = sigma_y = w / 2.
    return float(2.0 * np.sqrt((variance_x + variance_y) / 2.0))


def analytical_beam_radius(distance: float) -> float:
    """Calcula o raio gaussiano pela solução analítica."""
    rayleigh_range = np.pi * INITIAL_BEAM_RADIUS**2 / WAVELENGTH

    return float(INITIAL_BEAM_RADIUS * np.sqrt(1.0 + (distance / rayleigh_range) ** 2))


def test_initial_gaussian_beam_radius(gaussian_field):
    """Verifica se o campo inicial possui o raio esperado."""
    measured_radius = calculate_beam_radius(gaussian_field)

    assert measured_radius == pytest.approx(
        INITIAL_BEAM_RADIUS,
        rel=0.01,
    )


def test_rayleigh_range_prediction(gaussian_field):
    """Compara a propagação numérica com a solução analítica."""
    rayleigh_range = np.pi * INITIAL_BEAM_RADIUS**2 / WAVELENGTH

    propagated_field = propagate_angular_spectrum(
        gaussian_field,
        distance=rayleigh_range,
    )

    measured_radius = calculate_beam_radius(propagated_field)

    expected_radius = analytical_beam_radius(rayleigh_range)

    assert measured_radius == pytest.approx(
        expected_radius,
        rel=0.03,
    )


def test_gaussian_intensity_profile(gaussian_field):
    """Verifica o perfil transversal após uma distância de Rayleigh."""
    rayleigh_range = np.pi * INITIAL_BEAM_RADIUS**2 / WAVELENGTH

    propagated_field = propagate_angular_spectrum(
        gaussian_field,
        distance=rayleigh_range,
    )

    expected_radius = analytical_beam_radius(rayleigh_range)

    center_index = GRID_SIZE // 2

    x = propagated_field.x

    numerical_profile = propagated_field.intensity[center_index, :]
    numerical_profile = numerical_profile / np.max(numerical_profile)

    analytical_profile = np.exp(-2.0 * x**2 / expected_radius**2)

    # Compara a região central do perfil, evitando pontos
    # cuja intensidade seja numericamente muito pequena.
    relevant = analytical_profile > 0.1

    np.testing.assert_allclose(
        numerical_profile[relevant],
        analytical_profile[relevant],
        rtol=0.05,
        atol=0.01,
    )


@pytest.fixture
def aperture_field() -> OpticalField:
    """Cria uma onda plana para o experimento de difração."""
    x = (np.arange(APERTURE_GRID_SIZE) - APERTURE_GRID_SIZE // 2) * APERTURE_SPACING

    y = (np.arange(APERTURE_GRID_SIZE) - APERTURE_GRID_SIZE // 2) * APERTURE_SPACING

    data = np.ones(
        (APERTURE_GRID_SIZE, APERTURE_GRID_SIZE),
        dtype=np.complex128,
    )

    return OpticalField(
        data=data,
        x=x,
        y=y,
        wavelength=WAVELENGTH,
        z=0.0,
    )


def test_aperture_blocks_incident_field_outside(
    aperture_field,
):
    """Verifica o bloqueio geométrico antes da propagação."""
    aperture = Aperture(radius=APERTURE_RADIUS)

    transmitted_field = aperture.apply(aperture_field)

    x_mesh, y_mesh = aperture_field.grid.mesh

    radius_squared = x_mesh**2 + y_mesh**2

    outside = radius_squared > APERTURE_RADIUS**2

    assert np.all(transmitted_field.data[outside] == 0.0)


def test_aperture_diffraction_creates_field_outside_opening(
    aperture_field,
):
    """Verifica a formação de campo fora da abertura após propagação."""
    aperture = Aperture(radius=APERTURE_RADIUS)

    transmitted_field = aperture.apply(aperture_field)

    propagated_field = propagate_angular_spectrum(
        transmitted_field,
        distance=APERTURE_DISTANCE,
    )

    x_mesh, y_mesh = propagated_field.grid.mesh

    outside = x_mesh**2 + y_mesh**2 > APERTURE_RADIUS**2

    outside_intensity = np.sum(propagated_field.intensity[outside])

    total_intensity = np.sum(propagated_field.intensity)

    assert outside_intensity / total_intensity > 1e-6


def test_aperture_propagation_conserves_discrete_energy(
    aperture_field,
):
    """Verifica a conservação da energia discreta na propagação."""
    aperture = Aperture(radius=APERTURE_RADIUS)

    transmitted_field = aperture.apply(aperture_field)

    propagated_field = propagate_angular_spectrum(
        transmitted_field,
        distance=APERTURE_DISTANCE,
    )

    initial_energy = np.sum(transmitted_field.intensity)
    final_energy = np.sum(propagated_field.intensity)

    assert final_energy == pytest.approx(
        initial_energy,
        rel=1e-10,
    )


def test_circular_aperture_diffraction_is_symmetric(
    aperture_field,
):
    """Verifica a simetria da intensidade após a difração."""
    aperture = Aperture(radius=APERTURE_RADIUS)

    transmitted_field = aperture.apply(aperture_field)

    propagated_field = propagate_angular_spectrum(
        transmitted_field,
        distance=APERTURE_DISTANCE,
    )

    intensity = propagated_field.intensity

    np.testing.assert_allclose(
        intensity,
        intensity[::-1, :],
        rtol=1e-8,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        intensity,
        intensity[:, ::-1],
        rtol=1e-8,
        atol=1e-10,
    )
