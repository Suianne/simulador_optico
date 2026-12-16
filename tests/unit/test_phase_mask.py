import numpy as np
import pytest

from simulador_optico.components.phase_mask import PhaseMask
from simulador_optico.domain.field import OpticalField


@pytest.fixture
def optical_field():
    x = np.linspace(-1e-3, 1e-3, 10)
    y = np.linspace(-1e-3, 1e-3, 10)

    data = np.ones((10, 10), dtype=np.complex128)

    return OpticalField(
        data=data,
        x=x,
        y=y,
        wavelength=633e-9,
        z=0.5,
    )


def test_phase_mask_preserves_field_intensity(optical_field):
    phase = np.random.default_rng(42).uniform(
        -np.pi,
        np.pi,
        size=optical_field.shape,
    )

    result = PhaseMask(phase).apply(optical_field)

    np.testing.assert_allclose(
        result.intensity,
        optical_field.intensity,
    )


def test_phase_mask_changes_field_phase(optical_field):
    phase = np.full(optical_field.shape, np.pi / 2)

    result = PhaseMask(phase).apply(optical_field)

    np.testing.assert_allclose(
        result.data,
        1j * optical_field.data,
        atol=1e-12,
    )


def test_phase_mask_preserves_metadata(optical_field):
    phase = np.zeros(optical_field.shape)

    result = PhaseMask(phase).apply(optical_field)

    np.testing.assert_array_equal(result.x, optical_field.x)
    np.testing.assert_array_equal(result.y, optical_field.y)

    assert result.wavelength == optical_field.wavelength
    assert result.z == optical_field.z


def test_phase_mask_does_not_modify_input(optical_field):
    original_data = optical_field.data.copy()

    phase = np.full(optical_field.shape, np.pi)

    PhaseMask(phase).apply(optical_field)

    np.testing.assert_array_equal(
        optical_field.data,
        original_data,
    )


def test_phase_mask_rejects_incompatible_shape(optical_field):
    phase = np.zeros((5, 5))

    with pytest.raises(ValueError):
        PhaseMask(phase).apply(optical_field)


def test_phase_mask_is_immutable():
    phase = np.zeros((5, 5))

    mask = PhaseMask(phase)

    with pytest.raises(ValueError):
        mask.phase[0, 0] = 1.0

    phase[0, 0] = 2.0

    assert mask.phase[0, 0] == 0.0
