"""Testes unitários para CartesianGrid."""

import numpy as np
import pytest

from simulador_optico.domain.coordinates import CartesianGrid


@pytest.fixture
def valid_grid() -> CartesianGrid:
    """Cria uma malha cartesiana válida."""

    return CartesianGrid.from_bounds(
        x_min=-1e-3,
        x_max=1e-3,
        y_min=-2e-3,
        y_max=2e-3,
        nx=5,
        ny=9,
    )


def test_grid_creation(valid_grid):
    """Verifica a criação da malha."""

    assert valid_grid.shape == (9, 5)
    assert valid_grid.nx == 5
    assert valid_grid.ny == 9


def test_grid_spacing(valid_grid):
    """Verifica os espaçamentos espaciais."""

    assert valid_grid.dx == pytest.approx(5e-4)
    assert valid_grid.dy == pytest.approx(5e-4)


def test_grid_mesh_shape(valid_grid):
    """Verifica as dimensões das matrizes X e Y."""

    x_mesh, y_mesh = valid_grid.mesh

    assert x_mesh.shape == (9, 5)
    assert y_mesh.shape == (9, 5)


def test_grid_mesh_coordinates(valid_grid):
    """Verifica a orientação das coordenadas matriciais."""

    x_mesh, y_mesh = valid_grid.mesh

    np.testing.assert_allclose(x_mesh[0, :], valid_grid.x)
    np.testing.assert_allclose(y_mesh[:, 0], valid_grid.y)


def test_grid_extent(valid_grid):
    """Verifica os limites externos da malha."""

    x_min, x_max, y_min, y_max = valid_grid.extent

    assert x_min == pytest.approx(-1.25e-3)
    assert x_max == pytest.approx(1.25e-3)
    assert y_min == pytest.approx(-2.25e-3)
    assert y_max == pytest.approx(2.25e-3)


def test_grid_axes_are_read_only(valid_grid):
    """Verifica a proteção dos eixos contra modificações."""

    with pytest.raises(ValueError):
        valid_grid.x[0] = 0.0

    with pytest.raises(ValueError):
        valid_grid.y[0] = 0.0


@pytest.mark.parametrize(
    ("nx", "ny"),
    [(1, 5), (5, 1), (0, 5), (5, 0)],
)
def test_invalid_grid_resolution(nx, ny):
    """Rejeita resoluções menores que dois pontos."""

    with pytest.raises(ValueError):
        CartesianGrid.from_bounds(-1.0, 1.0, -1.0, 1.0, nx, ny)


def test_invalid_grid_bounds():
    """Rejeita limites espaciais inválidos."""

    with pytest.raises(ValueError):
        CartesianGrid.from_bounds(1.0, -1.0, -1.0, 1.0, 5, 5)


def test_non_uniform_axis():
    """Rejeita eixos não uniformemente espaçados."""

    with pytest.raises(ValueError):
        CartesianGrid(
            x=np.array([0.0, 1.0, 3.0]),
            y=np.array([0.0, 1.0, 2.0]),
        )


def test_non_finite_axis():
    """Rejeita coordenadas não finitas."""

    with pytest.raises(ValueError):
        CartesianGrid(
            x=np.array([0.0, np.nan, 2.0]),
            y=np.array([0.0, 1.0, 2.0]),
        )
