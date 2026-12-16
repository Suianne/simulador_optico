"""
Representação de uma malha cartesiana uniforme em um plano transversal.

Convenções:
    - x: coordenadas horizontais [m].
    - y: coordenadas verticais [m].
    - shape: (ny, nx).
    - dx e dy: espaçamentos entre pontos consecutivos [m].
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def _validate_axis(
    values: NDArray[np.float64],
    name: str,
) -> NDArray[np.float64]:
    """Valida um eixo real, finito, crescente e uniformemente espaçado."""

    raw = np.asarray(values)

    if not np.issubdtype(raw.dtype, np.number):
        raise TypeError(f"O eixo {name} deve conter valores numéricos.")

    if not np.isrealobj(raw):
        raise TypeError(f"O eixo {name} deve conter valores reais.")

    if raw.ndim != 1:
        raise ValueError(f"O eixo {name} deve ser unidimensional.")

    if raw.size < 2:
        raise ValueError(f"O eixo {name} deve possuir pelo menos 2 pontos.")

    axis = np.array(raw, dtype=np.float64, copy=True)

    if not np.all(np.isfinite(axis)):
        raise ValueError(f"O eixo {name} contém valores não finitos.")

    differences = np.diff(axis)

    if np.any(differences <= 0):
        raise ValueError(f"O eixo {name} deve ser estritamente crescente.")

    spacing = float(differences[0])

    tolerance = max(
        abs(spacing) * 1e-10,
        np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(axis)))) * 8,
    )

    if not np.allclose(
        differences,
        spacing,
        rtol=1e-7,
        atol=tolerance,
    ):
        raise ValueError(f"O eixo {name} deve possuir espaçamento uniforme.")

    axis.setflags(write=False)
    return axis


def _validate_bound(value: float, name: str) -> float:
    """Valida um limite espacial real e finito."""

    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} deve ser um número real.")

    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} deve ser um número real.")

    result = float(value)

    if not np.isfinite(result):
        raise ValueError(f"{name} deve ser finito.")

    return result


@dataclass(frozen=True, slots=True)
class CartesianGrid:
    """
    Malha cartesiana uniforme em um plano transversal.

    Attributes:
        x: Coordenadas horizontais em metros.
        y: Coordenadas verticais em metros.

    Notes:
        Os eixos são armazenados como vetores independentes e
        protegidos contra modificações diretas.
    """

    x: NDArray[np.float64]
    y: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Valida e normaliza os eixos da malha."""

        x = _validate_axis(self.x, "x")
        y = _validate_axis(self.y, "y")

        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)

    @classmethod
    def from_bounds(
        cls,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        nx: int,
        ny: int,
    ) -> "CartesianGrid":
        """
        Cria uma malha a partir dos limites espaciais e da resolução.

        Os limites representam as posições dos centros dos pontos
        extremos, não as bordas externas dos pixels.
        """

        bounds = {
            "x_min": _validate_bound(x_min, "x_min"),
            "x_max": _validate_bound(x_max, "x_max"),
            "y_min": _validate_bound(y_min, "y_min"),
            "y_max": _validate_bound(y_max, "y_max"),
        }

        if bounds["x_max"] <= bounds["x_min"]:
            raise ValueError("x_max deve ser maior que x_min.")

        if bounds["y_max"] <= bounds["y_min"]:
            raise ValueError("y_max deve ser maior que y_min.")

        for value, name in ((nx, "nx"), (ny, "ny")):
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, np.integer)
            ):
                raise TypeError(f"{name} deve ser um número inteiro.")

            if value < 2:
                raise ValueError(f"{name} deve ser pelo menos 2.")

        x = np.linspace(bounds["x_min"], bounds["x_max"], int(nx))
        y = np.linspace(bounds["y_min"], bounds["y_max"], int(ny))

        return cls(x=x, y=y)

    @property
    def nx(self) -> int:
        """Número de pontos no eixo horizontal."""
        return int(self.x.size)

    @property
    def ny(self) -> int:
        """Número de pontos no eixo vertical."""
        return int(self.y.size)

    @property
    def shape(self) -> tuple[int, int]:
        """Dimensões da malha no formato (ny, nx)."""
        return self.ny, self.nx

    @property
    def dx(self) -> float:
        """Espaçamento horizontal em metros."""
        return float(self.x[1] - self.x[0])

    @property
    def dy(self) -> float:
        """Espaçamento vertical em metros."""
        return float(self.y[1] - self.y[0])

    @property
    def mesh(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Retorna as matrizes de coordenadas X e Y.

        O formato de ambas é (ny, nx).
        """

        return np.meshgrid(self.x, self.y, indexing="xy")

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """
        Retorna os limites externos da malha.

        Returns:
            (x_min, x_max, y_min, y_max), considerando meia célula
            além dos centros dos pontos extremos.
        """

        return (
            float(self.x[0] - self.dx / 2),
            float(self.x[-1] + self.dx / 2),
            float(self.y[0] - self.dy / 2),
            float(self.y[-1] + self.dy / 2),
        )
