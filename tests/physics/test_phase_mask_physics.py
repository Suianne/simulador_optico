import numpy as np

from simulador_optico.components.phase_mask import PhaseMask
from simulador_optico.domain.coordinates import CartesianGrid
from simulador_optico.physics.models.gaussian_beam import GaussianBeam
from simulador_optico.physics.propagation.angular_spectrum import (
    propagate_angular_spectrum,
)


WAVELENGTH = 633e-9
GRID_SIZE = 256
SPACING = 10e-6
WAIST_RADIUS = 0.5e-3


def create_gaussian_field():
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

    return beam.generate_field(grid, z=0.0)


def test_phase_mask_preserves_intensity_at_application():
    optical_field = create_gaussian_field()

    phase = np.random.default_rng(42).uniform(
        -np.pi,
        np.pi,
        size=optical_field.shape,
    )

    result = PhaseMask(phase).apply(optical_field)

    np.testing.assert_allclose(
        result.intensity,
        optical_field.intensity,
        rtol=1e-12,
        atol=1e-12,
    )


def test_constant_phase_changes_only_global_phase():
    optical_field = create_gaussian_field()

    phase_value = np.pi / 3
    phase = np.full(optical_field.shape, phase_value)

    result = PhaseMask(phase).apply(optical_field)

    expected = optical_field.data * np.exp(1j * phase_value)

    np.testing.assert_allclose(
        result.data,
        expected,
        rtol=1e-12,
        atol=1e-12,
    )

    np.testing.assert_allclose(
        result.intensity,
        optical_field.intensity,
        rtol=1e-12,
        atol=1e-12,
    )


def test_spatial_phase_changes_propagated_intensity():
    optical_field = create_gaussian_field()

    x_grid, y_grid = optical_field.grid.mesh

    phase = 2e6 * x_grid**2

    masked_field = PhaseMask(phase).apply(optical_field)

    distance = 0.5

    reference_propagated = propagate_angular_spectrum(
        optical_field,
        distance,
    )

    masked_propagated = propagate_angular_spectrum(
        masked_field,
        distance,
    )

    difference = np.linalg.norm(
        masked_propagated.intensity - reference_propagated.intensity
    )

    reference_norm = np.linalg.norm(reference_propagated.intensity)

    relative_difference = difference / reference_norm

    assert relative_difference > 1e-3
