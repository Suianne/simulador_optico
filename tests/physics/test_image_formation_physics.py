import pytest

from simulador_optico.physics.models.abcd import ABCDMatrix
from simulador_optico.physics.models.image_formation import ImageFormation


def create_single_lens_system(
    object_distance: float,
    image_distance: float,
    focal_length: float,
) -> ImageFormation:
    """Constrói um sistema objeto-lente-imagem."""

    propagation_before = ABCDMatrix.free_space(object_distance)
    lens = ABCDMatrix.thin_lens(focal_length)
    propagation_after = ABCDMatrix.free_space(image_distance)

    system = propagation_after.compose(lens.compose(propagation_before))

    return ImageFormation(system)


def test_two_focal_length_system_forms_conjugate_image():
    model = create_single_lens_system(
        object_distance=0.2,
        image_distance=0.2,
        focal_length=0.1,
    )

    assert model.is_conjugate
    assert model.magnification == pytest.approx(-1.0)


def test_image_formation_matches_gaussian_lens_equation():
    object_distance = 0.15
    focal_length = 0.1
    image_distance = 0.3

    model = create_single_lens_system(
        object_distance=object_distance,
        image_distance=image_distance,
        focal_length=focal_length,
    )

    assert model.is_conjugate

    expected_magnification = -image_distance / object_distance

    assert model.magnification == pytest.approx(expected_magnification)


def test_real_image_is_inverted():
    model = create_single_lens_system(
        object_distance=0.15,
        image_distance=0.3,
        focal_length=0.1,
    )

    assert model.is_inverted
    assert model.is_magnified


def test_object_inside_focal_length_does_not_form_real_image_at_positive_distance():
    model = create_single_lens_system(
        object_distance=0.05,
        image_distance=0.1,
        focal_length=0.1,
    )

    assert not model.is_conjugate


def create_two_lens_system(
    object_distance: float,
    lens_separation: float,
    focal_length_1: float,
    focal_length_2: float,
) -> ImageFormation:
    """Constrói um sistema composto por duas lentes finas."""

    propagation_before = ABCDMatrix.free_space(object_distance)
    lens_1 = ABCDMatrix.thin_lens(focal_length_1)
    propagation_between = ABCDMatrix.free_space(lens_separation)
    lens_2 = ABCDMatrix.thin_lens(focal_length_2)

    system = lens_2.compose(
        propagation_between.compose(lens_1.compose(propagation_before))
    )

    return ImageFormation(system)


def test_two_lens_system_image_distance():
    model = create_two_lens_system(
        object_distance=0.3,
        lens_separation=0.2,
        focal_length_1=0.1,
        focal_length_2=0.15,
    )

    assert model.image_distance == pytest.approx(-0.075)


def test_two_lens_system_magnification():
    model = create_two_lens_system(
        object_distance=0.3,
        lens_separation=0.2,
        focal_length_1=0.1,
        focal_length_2=0.15,
    )

    assert model.image_magnification == pytest.approx(-0.75)


def test_two_lens_system_virtual_image():
    model = create_two_lens_system(
        object_distance=0.3,
        lens_separation=0.2,
        focal_length_1=0.1,
        focal_length_2=0.15,
    )

    assert model.is_virtual_image
    assert not model.is_real_image


def test_two_lens_system_image_orientation():
    model = create_two_lens_system(
        object_distance=0.3,
        lens_separation=0.2,
        focal_length_1=0.1,
        focal_length_2=0.15,
    )

    assert model.image_magnification < 0.0


def test_two_lens_telescope_is_afocal():
    focal_length_1 = 0.1
    focal_length_2 = 0.15

    lens_1 = ABCDMatrix.thin_lens(focal_length_1)
    propagation = ABCDMatrix.free_space(focal_length_1 + focal_length_2)
    lens_2 = ABCDMatrix.thin_lens(focal_length_2)

    system = lens_2.compose(propagation.compose(lens_1))

    # Em um sistema afocal, C = 0.
    assert system.C == pytest.approx(0.0, abs=1e-12)

    # O sistema não forma uma imagem conjugada
    # entre os planos de referência das lentes.
    assert not ImageFormation(system).is_conjugate
