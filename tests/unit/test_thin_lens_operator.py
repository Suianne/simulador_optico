"""Testes unitários do operador de lente fina."""

import numpy as np
import pytest

from simulador_optico.domain.field import OpticalField
from simulador_optico.physics.operators.thin_lens import thin_lens_phase


@pytest.fixture
def valid_field() -> OpticalField:
    """Cria um campo óptico válido."""

    x = np.linspace(-1e-3, 1e-3, 5)
    y = np.linspace(-1e-3, 1e-3, 5)

    return OpticalField(
        data=np.ones((5, 5), dtype=complex),
        x=x,
        y=y,
        wavelength=633e-9,
    )


def test_phase_at_lens_center_is_zero(valid_field):
    """A fase deve ser zero no centro óptico."""

    phase = thin_lens_phase(
        valid_field,
        focal_length=0.1,
    )

    assert phase[2, 2] == pytest.approx(0.0)


def test_phase_distribution_is_symmetric(valid_field):
    """Verifica a simetria radial da fase."""

    phase = thin_lens_phase(
        valid_field,
        focal_length=0.1,
    )

    np.testing.assert_allclose(
        phase,
        np.flip(phase, axis=0),
    )

    np.testing.assert_allclose(
        phase,
        np.flip(phase, axis=1),
    )


def test_positive_focal_length_produces_negative_phase(valid_field):
    """Uma lente convergente produz fase negativa fora do centro."""

    phase = thin_lens_phase(
        valid_field,
        focal_length=0.1,
    )

    assert phase[2, 3] < 0


def test_negative_focal_length_produces_positive_phase(valid_field):
    """Uma lente divergente produz fase positiva fora do centro."""

    phase = thin_lens_phase(
        valid_field,
        focal_length=-0.1,
    )

    assert phase[2, 3] > 0


def test_invalid_focal_length(valid_field):
    """Rejeita distância focal nula."""

    with pytest.raises(ValueError):
        thin_lens_phase(valid_field, focal_length=0.0)


def test_invalid_center(valid_field):
    """Rejeita coordenadas não finitas do centro óptico."""

    with pytest.raises(ValueError):
        thin_lens_phase(
            valid_field,
            focal_length=0.1,
            center_x=np.nan,
        )
