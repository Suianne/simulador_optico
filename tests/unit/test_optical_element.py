"""Testes unitários para OpticalElement."""

import numpy as np
import pytest

from simulador_optico.domain.field import OpticalField
from simulador_optico.domain.optical_element import OpticalElement


class IdentityElement(OpticalElement):
    """Elemento de teste que mantém o campo inalterado."""

    def apply(self, optical_field: OpticalField) -> OpticalField:
        return OpticalField(
            data=optical_field.data,
            x=optical_field.x,
            y=optical_field.y,
            wavelength=optical_field.wavelength,
            z=optical_field.z,
        )


@pytest.fixture
def valid_field() -> OpticalField:
    """Cria um campo óptico válido."""

    x = np.linspace(-1e-3, 1e-3, 5)
    y = np.linspace(-1e-3, 1e-3, 5)

    data = np.ones((5, 5), dtype=np.complex128)

    return OpticalField(
        data=data,
        x=x,
        y=y,
        wavelength=633e-9,
    )


def test_optical_element_is_abstract():
    """Impede a instanciação direta da classe abstrata."""

    with pytest.raises(TypeError):
        OpticalElement()


def test_concrete_element_implements_interface(valid_field):
    """Verifica a implementação da interface abstrata."""

    element = IdentityElement()

    assert isinstance(element, OpticalElement)

    result = element.apply(valid_field)

    assert isinstance(result, OpticalField)


def test_identity_element_preserves_field(valid_field):
    """Verifica a preservação do campo pelo elemento de teste."""

    element = IdentityElement()
    result = element.apply(valid_field)

    np.testing.assert_array_equal(result.data, valid_field.data)
    np.testing.assert_array_equal(result.x, valid_field.x)
    np.testing.assert_array_equal(result.y, valid_field.y)

    assert result.wavelength == valid_field.wavelength
    assert result.z == valid_field.z


def test_identity_element_does_not_modify_input(valid_field):
    """Verifica que o campo original permanece inalterado."""

    original_data = valid_field.data.copy()

    element = IdentityElement()
    element.apply(valid_field)

    np.testing.assert_array_equal(valid_field.data, original_data)
