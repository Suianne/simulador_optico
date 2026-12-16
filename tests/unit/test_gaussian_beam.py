import numpy as np
import pytest

from simulador_optico.domain.coordinates import CartesianGrid
from simulador_optico.physics.models.gaussian_beam import GaussianBeam


@pytest.fixture
def beam() -> GaussianBeam:
    return GaussianBeam(
        w0=0.5e-3,
        wavelength=633e-9,
        z0=0.0,
        amplitude=1.0,
    )


@pytest.fixture
def grid() -> CartesianGrid:
    return CartesianGrid.from_bounds(
        x_min=-2e-3,
        x_max=2e-3,
        y_min=-2e-3,
        y_max=2e-3,
        nx=201,
        ny=201,
    )


def test_rayleigh_range(beam: GaussianBeam) -> None:
    expected = np.pi * beam.w0**2 / beam.wavelength

    assert beam.rayleigh_range == pytest.approx(expected)


def test_beam_radius_at_waist(beam: GaussianBeam) -> None:
    assert beam.beam_radius(0.0) == pytest.approx(beam.w0)


def test_beam_radius_at_rayleigh_range(
    beam: GaussianBeam,
) -> None:
    expected = beam.w0 * np.sqrt(2.0)

    assert beam.beam_radius(beam.rayleigh_range) == pytest.approx(expected)


def test_beam_radius_is_symmetric_around_waist(
    beam: GaussianBeam,
) -> None:
    distance = 2.0 * beam.rayleigh_range

    assert beam.beam_radius(distance) == pytest.approx(beam.beam_radius(-distance))


def test_radius_of_curvature_at_waist(
    beam: GaussianBeam,
) -> None:
    assert np.isinf(beam.radius_of_curvature(beam.z0))


def test_radius_of_curvature_sign(
    beam: GaussianBeam,
) -> None:
    assert beam.radius_of_curvature(beam.z0 + beam.rayleigh_range) > 0

    assert beam.radius_of_curvature(beam.z0 - beam.rayleigh_range) < 0


def test_gouy_phase_at_waist(beam: GaussianBeam) -> None:
    assert beam.gouy_phase(beam.z0) == pytest.approx(0.0)


def test_gouy_phase_at_rayleigh_range(
    beam: GaussianBeam,
) -> None:
    assert beam.gouy_phase(beam.z0 + beam.rayleigh_range) == pytest.approx(np.pi / 4.0)


def test_generate_field_at_waist(
    beam: GaussianBeam,
    grid: CartesianGrid,
) -> None:
    field = beam.generate_field(grid, z=beam.z0)

    center_y = grid.ny // 2
    center_x = grid.nx // 2

    assert field.data[center_y, center_x] == pytest.approx(beam.amplitude + 0j)


def test_generated_field_preserves_grid(
    beam: GaussianBeam,
    grid: CartesianGrid,
) -> None:
    field = beam.generate_field(grid, z=0.1)

    assert np.array_equal(field.x, grid.x)
    assert np.array_equal(field.y, grid.y)
    assert field.shape == grid.shape


def test_generated_field_preserves_physical_parameters(
    beam: GaussianBeam,
    grid: CartesianGrid,
) -> None:
    z = 0.15

    field = beam.generate_field(grid, z=z)

    assert field.wavelength == beam.wavelength
    assert field.z == z


@pytest.mark.parametrize(
    "parameters",
    [
        {"w0": 0.0},
        {"w0": -1.0},
        {"wavelength": 0.0},
        {"wavelength": -1.0},
        {"amplitude": -1.0},
        {"z0": np.inf},
        {"w0": np.nan},
    ],
)
def test_invalid_beam_parameters_are_rejected(
    parameters: dict[str, float],
) -> None:
    valid = {
        "w0": 0.5e-3,
        "wavelength": 633e-9,
        "z0": 0.0,
        "amplitude": 1.0,
    }

    valid.update(parameters)

    with pytest.raises((TypeError, ValueError)):
        GaussianBeam(**valid)


@pytest.mark.parametrize("z", [np.nan, np.inf, -np.inf])
def test_non_finite_observation_position_is_rejected(
    beam: GaussianBeam,
    z: float,
) -> None:
    with pytest.raises(ValueError):
        beam.generate_field(
            CartesianGrid.from_bounds(-1e-3, 1e-3, -1e-3, 1e-3, 11, 11),
            z=z,
        )
