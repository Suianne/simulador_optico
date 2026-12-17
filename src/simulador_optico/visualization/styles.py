"""Configurações e utilitários compartilhados de visualização."""

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from simulador_optico.domain.field import OpticalField

SpatialUnit = Literal["m", "mm", "um"]

UNIT_SCALE: dict[SpatialUnit, float] = {
    "m": 1.0,
    "mm": 1e3,
    "um": 1e6,
}

UNIT_LABEL: dict[SpatialUnit, str] = {
    "m": "m",
    "mm": "mm",
    "um": "µm",
}

PHASE_LIMITS: tuple[float, float] = (-np.pi, np.pi)

DEFAULT_INTENSITY_CMAP = "inferno"
DEFAULT_PHASE_CMAP = "twilight"


def get_coordinates(
    optical_field: OpticalField,
    unit: SpatialUnit,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Retorna as coordenadas espaciais convertidas para a unidade desejada.

    Parameters
    ----------
    optical_field : OpticalField
        Campo óptico cujas coordenadas serão convertidas.
    unit : SpatialUnit
        Unidade espacial de destino.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        Coordenadas x e y convertidas.
    """
    if unit not in UNIT_SCALE:
        raise ValueError(f"Unidade espacial não suportada: {unit!r}.")

    scale = UNIT_SCALE[unit]

    return optical_field.x * scale, optical_field.y * scale


def get_unit_label(unit: SpatialUnit) -> str:
    """Retorna o rótulo da unidade espacial.

    Parameters
    ----------
    unit : SpatialUnit
        Unidade espacial.

    Returns
    -------
    str
        Símbolo da unidade.
    """
    if unit not in UNIT_LABEL:
        raise ValueError(f"Unidade espacial não suportada: {unit!r}.")

    return UNIT_LABEL[unit]
