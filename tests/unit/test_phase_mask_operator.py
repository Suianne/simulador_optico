import numpy as np
import pytest

from simulador_optico.physics.operators.phase_mask import (
    apply_phase_mask,
)


def test_zero_phase_returns_unit_transmission():
    phase = np.zeros((5, 5))

    transmission = apply_phase_mask(phase)

    np.testing.assert_allclose(
        transmission,
        np.ones((5, 5), dtype=np.complex128),
    )


def test_phase_is_converted_to_complex_transmission():
    phase = np.array([[0.0, np.pi / 2], [np.pi, 3 * np.pi / 2]])

    transmission = apply_phase_mask(phase)

    expected = np.exp(1j * phase)

    np.testing.assert_allclose(transmission, expected)


def test_transmission_has_unit_magnitude():
    phase = np.random.default_rng(42).uniform(
        -2 * np.pi,
        2 * np.pi,
        size=(10, 10),
    )

    transmission = apply_phase_mask(phase)

    np.testing.assert_allclose(
        np.abs(transmission),
        1.0,
    )


@pytest.mark.parametrize(
    "phase",
    [
        np.array([1.0, 2.0]),
        np.array(1.0),
        np.empty((0, 3)),
        np.array([[0.0, np.nan]]),
        np.array([[0.0, np.inf]]),
    ],
)
def test_invalid_phase_is_rejected(phase):
    with pytest.raises(ValueError):
        apply_phase_mask(phase)


def test_complex_phase_is_rejected():
    phase = np.array([[1.0 + 1.0j]])

    with pytest.raises(TypeError):
        apply_phase_mask(phase)


def test_non_numeric_phase_is_rejected():
    phase = np.array([["invalid"]])

    with pytest.raises(TypeError):
        apply_phase_mask(phase)
