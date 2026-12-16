import numpy as np
import pytest

from simulador_optico.domain.coordinates import CartesianGrid
from simulador_optico.physics.models.abcd import ABCDMatrix
from simulador_optico.physics.models.gaussian_beam import GaussianBeam
from simulador_optico.physics.propagation.angular_spectrum import (
    propagate_angular_spectrum,
)


WAVELENGTH = 633e-9
WAIST_RADIUS = 0.3e-3
GRID_SIZE = 512
SPACING = 8e-6


def create_gaussian_beam():
    grid = CartesianGrid.from_bounds(
        x_min=-(GRID_SIZE // 2) * SPACING,
        x_max=(GRID_SIZE // 2) * SPACING,
        y_min=-(GRID_SIZE // 2) * SPACING,
        y_max=(GRID_SIZE // 2) * SPACING,
        nx=GRID_SIZE,
        ny=GRID_SIZE,
    )

    beam = GaussianBeam(
        w0=WAIST_RADIUS,
        wavelength=WAVELENGTH,
    )

    return beam, beam.generate_field(grid, z=0.0)


def beam_radius_from_q(q, wavelength):
    """Obtém o raio gaussiano a partir do parâmetro complexo q."""
    inverse_q = 1.0 / q

    return np.sqrt(-wavelength / (np.pi * inverse_q.imag))


def curvature_from_q(q):
    """Obtém o raio de curvatura a partir de q."""
    inverse_q = 1.0 / q

    if np.isclose(inverse_q.real, 0.0, atol=1e-14):
        return np.inf

    return 1.0 / inverse_q.real


def second_moment_radius(optical_field):
    """Calcula o raio gaussiano equivalente pelo segundo momento."""
    x_grid, y_grid = optical_field.grid.mesh
    intensity = optical_field.intensity

    total_intensity = np.sum(intensity)

    mean_x = np.sum(intensity * x_grid) / total_intensity
    mean_y = np.sum(intensity * y_grid) / total_intensity

    variance_x = np.sum(intensity * (x_grid - mean_x) ** 2) / total_intensity

    variance_y = np.sum(intensity * (y_grid - mean_y) ** 2) / total_intensity

    return 2.0 * np.sqrt((variance_x + variance_y) / 2.0)


def test_abcd_matches_gaussian_beam_analytic_radius():
    beam, _ = create_gaussian_beam()

    distance = 0.25

    initial_q = 1j * beam.rayleigh_range

    matrix = ABCDMatrix.free_space(distance)

    propagated_q = matrix.transform_q(initial_q)

    expected_radius = beam.beam_radius(distance)
    calculated_radius = beam_radius_from_q(
        propagated_q,
        WAVELENGTH,
    )

    assert calculated_radius == pytest.approx(
        expected_radius,
        rel=1e-10,
    )


def test_abcd_matches_gaussian_beam_curvature():
    beam, _ = create_gaussian_beam()

    distance = 0.25

    initial_q = 1j * beam.rayleigh_range

    matrix = ABCDMatrix.free_space(distance)

    propagated_q = matrix.transform_q(initial_q)

    expected_curvature = beam.radius_of_curvature(distance)
    calculated_curvature = curvature_from_q(propagated_q)

    assert calculated_curvature == pytest.approx(
        expected_curvature,
        rel=1e-10,
    )


def test_abcd_matches_angular_spectrum_propagation():
    beam, optical_field = create_gaussian_beam()

    distance = 0.25

    initial_q = 1j * beam.rayleigh_range

    matrix = ABCDMatrix.free_space(distance)

    propagated_q = matrix.transform_q(initial_q)

    expected_radius = beam_radius_from_q(
        propagated_q,
        WAVELENGTH,
    )

    numerical_field = propagate_angular_spectrum(
        optical_field,
        distance,
    )

    numerical_radius = second_moment_radius(numerical_field)

    assert numerical_radius == pytest.approx(
        expected_radius,
        rel=0.02,
    )


def test_lens_matrix_matches_gaussian_beam_q_transformation():
    beam, _ = create_gaussian_beam()

    focal_length = 0.5

    initial_q = 1j * beam.rayleigh_range

    lens_matrix = ABCDMatrix.thin_lens(focal_length)

    transformed_q = lens_matrix.transform_q(initial_q)

    expected_q = initial_q / (1.0 - initial_q / focal_length)

    assert transformed_q == pytest.approx(
        expected_q,
        rel=1e-12,
    )


def test_composed_system_matches_sequential_q_transformation():
    beam, _ = create_gaussian_beam()

    initial_q = 1j * beam.rayleigh_range

    propagation = ABCDMatrix.free_space(0.2)
    lens = ABCDMatrix.thin_lens(0.5)

    composed = lens.compose(propagation)

    sequential_q = lens.transform_q(propagation.transform_q(initial_q))

    composed_q = composed.transform_q(initial_q)

    assert composed_q == pytest.approx(
        sequential_q,
        rel=1e-12,
    )
