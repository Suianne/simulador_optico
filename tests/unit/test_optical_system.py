import pytest

from simulador_optico.components.aperture import Aperture
from simulador_optico.components.lens import ThinLens
from simulador_optico.domain.optical_element import OpticalElement
from simulador_optico.domain.optical_system import OpticalSystem


def create_system() -> OpticalSystem:
    return OpticalSystem(
        elements=(
            ThinLens(focal_length=0.1),
            Aperture(radius=0.005),
        )
    )


def test_system_stores_elements_in_order():
    system = create_system()

    assert isinstance(system[0], ThinLens)
    assert isinstance(system[1], Aperture)


def test_system_count():
    system = create_system()

    assert system.count == 2
    assert len(system) == 2


def test_system_elements_are_immutable():
    system = create_system()

    with pytest.raises(AttributeError):
        system.elements.append(ThinLens(focal_length=0.2))


def test_system_is_iterable():
    system = create_system()

    elements = list(system)

    assert len(elements) == 2
    assert isinstance(elements[0], ThinLens)
    assert isinstance(elements[1], Aperture)


def test_empty_system_is_rejected():
    with pytest.raises(ValueError):
        OpticalSystem(elements=())


def test_invalid_element_is_rejected():
    with pytest.raises(TypeError):
        OpticalSystem(elements=(object(),))


def test_custom_optical_element_is_accepted():
    class DummyElement(OpticalElement):
        def apply(self, optical_field):
            return optical_field

    system = OpticalSystem(elements=(DummyElement(),))

    assert system.count == 1
