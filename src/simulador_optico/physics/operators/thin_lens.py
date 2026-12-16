"""
Operador matemático de uma lente fina ideal.

Aplica ao campo óptico a fase quadrática correspondente
a uma lente fina, sob aproximação paraxial.
"""

import numpy as np
from numpy.typing import NDArray

from simulador_optico.domain.field import OpticalField


def thin_lens_phase(
    optical_field: OpticalField,
    focal_length: float,
    center_x: float = 0.0,
    center_y: float = 0.0,
) -> NDArray[np.float64]:
    """
    Calcula a distribuição de fase imposta por uma lente fina.

    Args:
        optical_field: Campo óptico incidente.
        focal_length: Distância focal da lente [m].
        center_x: Coordenada horizontal do centro da lente [m].
        center_y: Coordenada vertical do centro da lente [m].

    Returns:
        Matriz de fase em radianos, com formato (ny, nx).

    Notes:
        Convenção de fase adotada:

            U(x, y) = A(x, y) * exp(i * phi(x, y))

        A fase da lente é:

            phi = -k/(2f) * ((x-x0)^2 + (y-y0)^2)

        A aproximação é válida paraxialmente e considera
        uma lente ideal, sem perdas ou aberrações.
    """

    for value, name in (
        (focal_length, "focal_length"),
        (center_x, "center_x"),
        (center_y, "center_y"),
    ):
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise TypeError(f"{name} deve ser um número real.")

        if not np.isfinite(value):
            raise ValueError(f"{name} deve ser finito.")

    if focal_length == 0:
        raise ValueError("A distância focal não pode ser zero.")

    k = 2.0 * np.pi / optical_field.wavelength

    x_mesh, y_mesh = optical_field.grid.mesh

    radius_squared = (x_mesh - center_x) ** 2 + (y_mesh - center_y) ** 2

    return -k * radius_squared / (2.0 * focal_length)
