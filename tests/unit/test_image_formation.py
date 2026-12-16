import pytest

from simulador_optico.physics.models.abcd import ABCDMatrix
from simulador_optico.physics.models.image_formation import ImageFormation


def test_conjugate_planes_are_detected():
    model = ImageFormation(ABCDMatrix(2.0, 0.0, 0.5, 0.5))

    assert model.is_conjugate


def test_non_conjugate_planes_are_detected():
    model = ImageFormation(ABCDMatrix(1.0, 0.5, 0.0, 1.0))

    assert not model.is_conjugate


def test_magnification_is_matrix_a():
    model = ImageFormation(ABCDMatrix(-2.0, 0.0, 0.5, -0.5))

    assert model.magnification == -2.0


def test_magnification_requires_conjugate_planes():
    model = ImageFormation(ABCDMatrix(1.0, 0.5, 0.0, 1.0))

    with pytest.raises(ValueError):
        _ = model.magnification


def test_positive_magnification_is_upright():
    model = ImageFormation(ABCDMatrix(2.0, 0.0, 0.5, 0.5))

    assert model.is_upright
    assert not model.is_inverted


def test_negative_magnification_is_inverted():
    model = ImageFormation(ABCDMatrix(-2.0, 0.0, 0.5, -0.5))

    assert model.is_inverted
    assert not model.is_upright


def test_magnified_image():
    model = ImageFormation(ABCDMatrix(2.0, 0.0, 0.5, 0.5))

    assert model.is_magnified
    assert not model.is_reduced


def test_reduced_image():
    model = ImageFormation(ABCDMatrix(0.5, 0.0, 0.5, 1.5))

    assert model.is_reduced
    assert not model.is_magnified


def test_same_size_image():
    model = ImageFormation(ABCDMatrix(-1.0, 0.0, 0.5, 1.5))

    assert model.is_same_size


def test_invalid_matrix_type():
    with pytest.raises(TypeError):
        ImageFormation(matrix="invalid")  # type: ignore[arg-type]


def test_image_distance_is_calculated():
    model = ImageFormation(ABCDMatrix(1.0, 0.5, -2.0, -1.0))

    assert model.image_distance == pytest.approx(0.5)


def test_image_magnification_is_calculated():
    model = ImageFormation(ABCDMatrix(1.0, 0.5, -1.0, 1.0))

    assert model.image_distance == pytest.approx(-0.5)
    assert model.image_magnification == pytest.approx(1.5)


def test_real_image_is_identified():
    model = ImageFormation(ABCDMatrix(1.0, 0.5, -2.0, -1.0))

    assert model.is_real_image
    assert not model.is_virtual_image


def test_virtual_image_is_identified():
    model = ImageFormation(ABCDMatrix(1.0, 0.5, 2.0, 1.0))

    assert model.image_distance == pytest.approx(-0.5)
    assert model.is_virtual_image
    assert not model.is_real_image


def test_image_at_infinity_raises_error():
    model = ImageFormation(ABCDMatrix(1.0, 0.5, -1.0, 0.0))

    with pytest.raises(ValueError, match="infinito"):
        _ = model.image_distance
