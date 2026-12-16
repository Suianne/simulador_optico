import numpy as np
import pytest

from simulador_optico.domain.coordinates import CartesianGrid
from simulador_optico.physics.models.gaussian_beam import GaussianBeam
from simulador_optico.physics.propagation.angular_spectrum import (
    propagate_angular_spectrum,
)


WAVELENGTH = 633e-9
WAIST_RADIUS = 0.5e-3
GRID_SIZE = 513
SPACING = 10e-6


@pytest.fixture
def beam() -> GaussianBeam:
    return GaussianBeam(
        w0=WAIST_RADIUS,
        wavelength=WAVELENGTH,
    )


@pytest.fixture
def grid() -> CartesianGrid:
    half_size = (GRID_SIZE - 1) * SPACING / 2

    return CartesianGrid.from_bounds(
        x_min=-half_size,
        x_max=half_size,
        y_min=-half_size,
        y_max=half_size,
        nx=GRID_SIZE,
        ny=GRID_SIZE,
    )


def calculate_beam_radius(field) -> float:
    """Calcula o raio gaussiano pelo segundo momento da intensidade."""

    intensity = field.intensity
    x_mesh, y_mesh = field.grid.mesh

    radial_squared = x_mesh**2 + y_mesh**2

    mean_radial_squared = np.sum(intensity * radial_squared) / np.sum(intensity)

    return float(np.sqrt(2.0 * mean_radial_squared))


def test_initial_field_has_expected_beam_radius(
    beam: GaussianBeam,
    grid: CartesianGrid,
) -> None:
    field = beam.generate_field(grid, z=0.0)

    measured_radius = calculate_beam_radius(field)

    assert measured_radius == pytest.approx(
        WAIST_RADIUS,
        rel=0.01,
    )


def test_angular_spectrum_matches_analytical_beam_radius(
    beam: GaussianBeam,
    grid: CartesianGrid,
) -> None:
    initial_field = beam.generate_field(grid, z=0.0)

    rayleigh_range = beam.rayleigh_range

    propagated_field = propagate_angular_spectrum(
        initial_field,
        distance=rayleigh_range,
    )

    analytical_radius = beam.beam_radius(rayleigh_range)
    numerical_radius = calculate_beam_radius(propagated_field)

    assert numerical_radius == pytest.approx(
        analytical_radius,
        rel=0.02,
    )


def test_propagated_field_matches_analytical_gaussian_field(
    beam: GaussianBeam,
    grid: CartesianGrid,
) -> None:
    initial_field = beam.generate_field(grid, z=0.0)

    propagated_field = propagate_angular_spectrum(
        initial_field,
        distance=beam.rayleigh_range,
    )

    analytical_field = beam.generate_field(
        grid,
        z=beam.rayleigh_range,
    )

    numerical_data = propagated_field.data
    analytical_data = analytical_field.data

    relative_error = np.linalg.norm(numerical_data - analytical_data) / np.linalg.norm(
        analytical_data
    )

    assert relative_error < 0.02
