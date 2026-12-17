import numpy as np

from simulador_optico.components.aperture import Aperture
from simulador_optico.components.lens import ThinLens
from simulador_optico.domain.field import OpticalField
from simulador_optico.domain.optical_system import OpticalSystem


def test_optical_system_applies_elements_in_sequence():
    """Verifica a interação sequencial entre os elementos e o campo."""

    coordinates = np.linspace(-0.005, 0.005, 101)

    field = OpticalField(
        data=np.ones((101, 101), dtype=np.complex128),
        x=coordinates,
        y=coordinates,
        wavelength=632.8e-9,
        z=0.0,
    )

    system = OpticalSystem(
        elements=(
            ThinLens(focal_length=0.1),
            Aperture(radius=0.002),
        )
    )

    initial_field = field

    for element in system:
        field = element.apply(field)

    assert field is not initial_field
    assert field.shape == initial_field.shape
    assert np.array_equal(field.x, initial_field.x)
    assert np.array_equal(field.y, initial_field.y)
    assert field.wavelength == initial_field.wavelength
    assert field.z == initial_field.z

    intensity = field.intensity

    assert np.any(intensity > 0)
    assert np.any(intensity == 0)


def test_optical_system_preserves_element_order():
    """Verifica se a ordem dos componentes é preservada na integração."""

    lens = ThinLens(focal_length=0.1)
    aperture = Aperture(radius=0.002)

    system = OpticalSystem(elements=(lens, aperture))

    assert system.elements[0] is lens
    assert system.elements[1] is aperture
