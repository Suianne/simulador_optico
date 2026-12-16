import numpy as np
import pytest

from simulador_optico.physics.models.abcd import ABCDMatrix


def test_free_space_matrix():
    matrix = ABCDMatrix.free_space(0.5)

    assert matrix.A == 1.0
    assert matrix.B == 0.5
    assert matrix.C == 0.0
    assert matrix.D == 1.0


def test_thin_lens_matrix():
    matrix = ABCDMatrix.thin_lens(0.2)

    assert matrix.A == 1.0
    assert matrix.B == 0.0
    assert matrix.C == -5.0
    assert matrix.D == 1.0


def test_diverging_lens_matrix():
    matrix = ABCDMatrix.thin_lens(-0.25)

    assert matrix.C == 4.0


def test_free_space_determinant():
    matrix = ABCDMatrix.free_space(2.0)

    assert matrix.determinant == pytest.approx(1.0)


def test_lens_determinant():
    matrix = ABCDMatrix.thin_lens(0.15)

    assert matrix.determinant == pytest.approx(1.0)


def test_compose_two_free_spaces():
    first = ABCDMatrix.free_space(0.2)
    second = ABCDMatrix.free_space(0.3)

    result = second.compose(first)

    expected = ABCDMatrix.free_space(0.5)

    assert result.A == pytest.approx(expected.A)
    assert result.B == pytest.approx(expected.B)
    assert result.C == pytest.approx(expected.C)
    assert result.D == pytest.approx(expected.D)


def test_compose_lens_and_free_space():
    lens = ABCDMatrix.thin_lens(0.2)
    propagation = ABCDMatrix.free_space(0.1)

    result = propagation.compose(lens)

    assert result.A == pytest.approx(0.5)
    assert result.B == pytest.approx(0.1)
    assert result.C == pytest.approx(-5.0)
    assert result.D == pytest.approx(1.0)


def test_composition_preserves_unit_determinant():
    first = ABCDMatrix.free_space(0.3)
    second = ABCDMatrix.thin_lens(0.2)

    result = second.compose(first)

    assert result.determinant == pytest.approx(1.0)


def test_transform_q_free_space():
    matrix = ABCDMatrix.free_space(0.5)
    q = 1j * 0.2

    result = matrix.transform_q(q)

    assert result == pytest.approx(q + 0.5)


def test_transform_q_thin_lens():
    matrix = ABCDMatrix.thin_lens(0.2)
    q = 1j * 0.2

    result = matrix.transform_q(q)

    expected = q / (1.0 - q / 0.2)

    assert result == pytest.approx(expected)


def test_transform_q_rejects_zero_denominator():
    matrix = ABCDMatrix(
        A=1.0,
        B=0.0,
        C=1.0,
        D=0.0,
    )

    with pytest.raises(ValueError):
        matrix.transform_q(0.0)


@pytest.mark.parametrize(
    "distance",
    [-1.0, -0.5],
)
def test_negative_free_space_distance_is_rejected(distance):
    with pytest.raises(ValueError):
        ABCDMatrix.free_space(distance)


@pytest.mark.parametrize(
    "focal_length",
    [0.0, float("inf"), float("-inf"), float("nan")],
)
def test_invalid_focal_length_is_rejected(focal_length):
    with pytest.raises((ValueError, TypeError)):
        ABCDMatrix.thin_lens(focal_length)


@pytest.mark.parametrize(
    "coefficients",
    [
        (float("nan"), 0.0, 0.0, 1.0),
        (1.0, float("inf"), 0.0, 1.0),
        (1.0, 0.0, float("-inf"), 1.0),
    ],
)
def test_non_finite_matrix_coefficients_are_rejected(coefficients):
    with pytest.raises(ValueError):
        ABCDMatrix(*coefficients)


def test_boolean_coefficient_is_rejected():
    with pytest.raises(TypeError):
        ABCDMatrix(
            A=True,
            B=0.0,
            C=0.0,
            D=1.0,
        )


def test_composition_rejects_invalid_type():
    matrix = ABCDMatrix.free_space(0.1)

    with pytest.raises(TypeError):
        matrix.compose("invalid")


def test_transform_q_rejects_non_finite_value():
    matrix = ABCDMatrix.free_space(0.1)

    with pytest.raises(ValueError):
        matrix.transform_q(complex(float("inf"), 1.0))


def test_transform_q_rejects_invalid_type():
    matrix = ABCDMatrix.free_space(0.1)

    with pytest.raises(TypeError):
        matrix.transform_q("invalid")
