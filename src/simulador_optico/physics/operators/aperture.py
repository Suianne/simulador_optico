"""Operador de transmissão de uma abertura circular ideal."""

from numbers import Real

import numpy as np
from numpy.typing import NDArray

from simulador_optico.domain.field import OpticalField


def _validate_parameter(value: float, name: str) -> float:
    """Valida um parâmetro escalar real e finito."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} deve ser um número real.")

    if not np.isfinite(value):
        raise ValueError(f"{name} deve ser finito.")

    return float(value)


def aperture_transmission(
    optical_field: OpticalField,
    radius: float,
    center_x: float = 0.0,
    center_y: float = 0.0,
) -> NDArray[np.float64]:
    """Calcula a transmissão de uma abertura circular ideal.

    Parameters
    ----------
    optical_field : OpticalField
        Campo óptico sobre o qual a abertura será aplicada.
    radius : float
        Raio da abertura, em metros.
    center_x : float, optional
        Coordenada x do centro da abertura, em metros.
    center_y : float, optional
        Coordenada y do centro da abertura, em metros.

    Returns
    -------
    NDArray[np.float64]
        Matriz de transmissão, com valores 0 ou 1.
    """
    radius = _validate_parameter(radius, "radius")
    center_x = _validate_parameter(center_x, "center_x")
    center_y = _validate_parameter(center_y, "center_y")

    if radius <= 0:
        raise ValueError("O raio da abertura deve ser positivo.")

    x_mesh, y_mesh = optical_field.grid.mesh

    radius_squared = (x_mesh - center_x) ** 2 + (y_mesh - center_y) ** 2

    return (radius_squared <= radius**2).astype(np.float64)
