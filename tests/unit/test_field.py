"""Testes unitários para OpticalField."""

import numpy as np
import pytest

from simulador_optico.domain.coordinates import CartesianGrid
from simulador_optico.domain.field import OpticalField


@pytest.fixture
def valid_field() -> OpticalField:
    """Cria um campo óptico válido para os testes."""

    x = np.linspace(-1e-3, 1e-3, 5)
    y = np.linspace(-1e-3, 1e-3, 4)

    data = np.ones((4, 5), dtype=np.complex128)

    return OpticalField(
        data=data,
        x=x,
        y=y,
        wavelength=633e-9,
    )


def test_field_creation(valid_field):
    """Verifica a criação de um campo válido."""

    assert valid_field.shape == (4, 5)
    assert valid_field.wavelength == pytest.approx(633e-9)
    assert valid_field.z == 0.0


def test_real_data_is_converted_to_complex():
    """Verifica a conversão de dados reais para complex128."""

    field = OpticalField(
        data=np.ones((3, 3)),
        x=np.arange(3, dtype=float),
        y=np.arange(3, dtype=float),
        wavelength=633e-9,
    )

    assert field.data.dtype == np.complex128


def test_intensity_calculation():
    """Verifica o cálculo da intensidade."""

    data = np.full((3, 3), 3 + 4j)

    field = OpticalField(
        data=data,
        x=np.arange(3, dtype=float),
        y=np.arange(3, dtype=float),
        wavelength=633e-9,
    )

    np.testing.assert_allclose(field.intensity, 25.0)


def test_phase_calculation():
    """Verifica o cálculo da fase."""

    data = np.full((3, 3), 1j)

    field = OpticalField(
        data=data,
        x=np.arange(3, dtype=float),
        y=np.arange(3, dtype=float),
        wavelength=633e-9,
    )

    np.testing.assert_allclose(field.phase, np.pi / 2)


def test_spatial_spacing(valid_field):
    """Verifica os espaçamentos da malha."""

    assert valid_field.dx == pytest.approx(5e-4)
    assert valid_field.dy == pytest.approx(2 / 3 * 1e-3)


def test_invalid_field_dimensions():
    """Rejeita matrizes que não sejam bidimensionais."""

    with pytest.raises(ValueError):
        OpticalField(
            data=np.ones(5),
            x=np.arange(5),
            y=np.arange(5),
            wavelength=633e-9,
        )


def test_incompatible_dimensions():
    """Rejeita incompatibilidade entre matriz e coordenadas."""

    with pytest.raises(ValueError):
        OpticalField(
            data=np.ones((3, 3)),
            x=np.arange(4),
            y=np.arange(3),
            wavelength=633e-9,
        )


@pytest.mark.parametrize("wavelength", [0, -1, np.nan, np.inf])
def test_invalid_wavelength(wavelength):
    """Rejeita comprimentos de onda inválidos."""

    with pytest.raises(ValueError):
        OpticalField(
            data=np.ones((3, 3)),
            x=np.arange(3),
            y=np.arange(3),
            wavelength=wavelength,
        )


def test_non_uniform_coordinates():
    """Rejeita coordenadas não uniformemente espaçadas."""

    with pytest.raises(ValueError):
        OpticalField(
            data=np.ones((3, 3)),
            x=np.array([0.0, 1.0, 3.0]),
            y=np.arange(3),
            wavelength=633e-9,
        )


def test_non_finite_field():
    """Rejeita campos com valores não finitos."""

    data = np.ones((3, 3), dtype=complex)
    data[0, 0] = np.nan

    with pytest.raises(ValueError):
        OpticalField(
            data=data,
            x=np.arange(3),
            y=np.arange(3),
            wavelength=633e-9,
        )


def test_data_is_read_only(valid_field):
    """Impede modificações diretas nos dados internos."""

    with pytest.raises(ValueError):
        valid_field.data[0, 0] = 10 + 0j


def test_coordinates_are_read_only(valid_field):
    """Impede modificações diretas nas coordenadas."""

    with pytest.raises(ValueError):
        valid_field.x[0] = 10


def test_field_uses_cartesian_grid(valid_field):
    """Verifica a integração entre OpticalField e CartesianGrid."""

    assert isinstance(valid_field.grid, CartesianGrid)
    assert valid_field.grid.shape == valid_field.shape


def test_field_coordinates_match_grid(valid_field):
    """Verifica se as coordenadas do campo pertencem à sua malha."""

    np.testing.assert_array_equal(valid_field.x, valid_field.grid.x)
    np.testing.assert_array_equal(valid_field.y, valid_field.grid.y)


def test_field_spacing_matches_grid(valid_field):
    """Verifica se os espaçamentos são delegados à malha."""

    assert valid_field.dx == valid_field.grid.dx
    assert valid_field.dy == valid_field.grid.dy


def test_field_extent_matches_grid(valid_field):
    """Verifica se os limites físicos correspondem à malha."""

    assert valid_field.extent == valid_field.grid.extent
