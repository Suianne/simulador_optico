"""Testes unitários para ThinLens."""

import numpy as np
import pytest

from simulador_optico.components.lens import ThinLens
from simulador_optico.domain.field import OpticalField
from simulador_optico.domain.optical_element import OpticalElement


@pytest.fixture
def valid_field() -> OpticalField:
    """Cria um campo óptico válido."""

    x = np.linspace(-1e-3, 1e-3, 9)
    y = np.linspace(-1e-3, 1e-3, 9)

    data = np.ones((9, 9), dtype=complex)

    return OpticalField(
        data=data,
        x=x,
        y=y,
        wavelength=633e-9,
        z=0.5,
    )


def test_thin_lens_implements_optical_element():
    """Verifica a herança da interface óptica."""

    lens = ThinLens(focal_length=0.1)

    assert isinstance(lens, OpticalElement)


def test_thin_lens_preserves_intensity(valid_field):
    """Uma lente ideal não deve modificar a intensidade."""

    lens = ThinLens(focal_length=0.1)

    result = lens.apply(valid_field)

    np.testing.assert_allclose(
        result.intensity,
        valid_field.intensity,
    )


def test_thin_lens_modifies_phase(valid_field):
    """Verifica se a lente modifica a fase do campo."""

    lens = ThinLens(focal_length=0.1)

    result = lens.apply(valid_field)

    assert not np.allclose(result.data, valid_field.data)


def test_thin_lens_preserves_field_metadata(valid_field):
    """Verifica a preservação das propriedades do campo."""

    result = ThinLens(focal_length=0.1).apply(valid_field)

    np.testing.assert_array_equal(result.x, valid_field.x)
    np.testing.assert_array_equal(result.y, valid_field.y)

    assert result.wavelength == valid_field.wavelength
    assert result.z == valid_field.z


def test_thin_lens_does_not_modify_input(valid_field):
    """Verifica que o campo original permanece inalterado."""

    original_data = valid_field.data.copy()

    ThinLens(focal_length=0.1).apply(valid_field)

    np.testing.assert_array_equal(valid_field.data, original_data)


def test_invalid_focal_length():
    """Rejeita distância focal nula."""

    with pytest.raises(ValueError):
        ThinLens(focal_length=0.0)


def test_diverging_lens_is_valid():
    """Aceita distância focal negativa."""

    lens = ThinLens(focal_length=-0.1)

    assert lens.focal_length == pytest.approx(-0.1)


def test_lens_with_displaced_center(valid_field):
    """Aceita lente com centro óptico deslocado."""

    lens = ThinLens(
        focal_length=0.1,
        center_x=1e-4,
        center_y=-1e-4,
    )

    result = lens.apply(valid_field)

    assert isinstance(result, OpticalField)
