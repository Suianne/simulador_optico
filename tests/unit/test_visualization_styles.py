"""Testes para os utilitários compartilhados de visualização."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from simulador_optico.domain.field import OpticalField
from simulador_optico.visualization.styles import (
    DEFAULT_INTENSITY_CMAP,
    DEFAULT_PHASE_CMAP,
    PHASE_LIMITS,
    UNIT_LABEL,
    UNIT_SCALE,
    get_coordinates,
    get_unit_label,
)


@pytest.fixture
def optical_field() -> OpticalField:
    """Cria um campo óptico para os testes de conversão de coordenadas."""
    x = np.linspace(-2e-3, 2e-3, 5)
    y = np.linspace(-1e-3, 1e-3, 3)
    data = np.ones((3, 5), dtype=np.complex128)

    return OpticalField(
        data=data,
        x=x,
        y=y,
        wavelength=632.8e-9,
        z=0.1,
    )


def test_get_coordinates_converts_meters_to_millimeters(
    optical_field: OpticalField,
) -> None:
    """Verifica a conversão das coordenadas para milímetros."""
    x, y = get_coordinates(optical_field, "mm")

    assert_allclose(x, optical_field.x * 1e3)
    assert_allclose(y, optical_field.y * 1e3)


def test_get_coordinates_converts_meters_to_micrometers(
    optical_field: OpticalField,
) -> None:
    """Verifica a conversão das coordenadas para micrômetros."""
    x, y = get_coordinates(optical_field, "um")

    assert_allclose(x, optical_field.x * 1e6)
    assert_allclose(y, optical_field.y * 1e6)


def test_get_coordinates_preserves_meters(
    optical_field: OpticalField,
) -> None:
    """Verifica que as coordenadas permanecem em metros."""
    x, y = get_coordinates(optical_field, "m")

    assert_allclose(x, optical_field.x)
    assert_allclose(y, optical_field.y)


@pytest.mark.parametrize(
    ("unit", "expected_label"),
    [
        ("m", "m"),
        ("mm", "mm"),
        ("um", "µm"),
    ],
)
def test_get_unit_label_returns_correct_label(
    unit: str,
    expected_label: str,
) -> None:
    """Verifica os rótulos das unidades espaciais."""
    assert get_unit_label(unit) == expected_label


@pytest.mark.parametrize("unit", ["cm", "nm", "invalid", ""])
def test_get_coordinates_rejects_unsupported_units(
    optical_field: OpticalField,
    unit: str,
) -> None:
    """Verifica a rejeição de unidades não suportadas."""
    with pytest.raises(ValueError, match="Unidade espacial não suportada"):
        get_coordinates(optical_field, unit)  # type: ignore[arg-type]


@pytest.mark.parametrize("unit", ["cm", "nm", "invalid", ""])
def test_get_unit_label_rejects_unsupported_units(unit: str) -> None:
    """Verifica a rejeição de rótulos para unidades não suportadas."""
    with pytest.raises(ValueError, match="Unidade espacial não suportada"):
        get_unit_label(unit)  # type: ignore[arg-type]


def test_phase_limits_are_minus_pi_and_plus_pi() -> None:
    """Verifica os limites definidos para a representação da fase."""
    assert_allclose(PHASE_LIMITS, (-np.pi, np.pi))


def test_visualization_style_constants() -> None:
    """Verifica as configurações padrão compartilhadas."""
    assert UNIT_SCALE == {
        "m": 1.0,
        "mm": 1e3,
        "um": 1e6,
    }

    assert UNIT_LABEL == {
        "m": "m",
        "mm": "mm",
        "um": "µm",
    }

    assert DEFAULT_INTENSITY_CMAP == "inferno"
    assert DEFAULT_PHASE_CMAP == "twilight"
