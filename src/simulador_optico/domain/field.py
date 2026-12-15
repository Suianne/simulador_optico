"""
Representação do campo óptico complexo em um plano transversal.

O módulo define OpticalField, responsável por armazenar o campo
complexo, suas coordenadas espaciais e seus parâmetros físicos.

Convenções:
    - data.shape = (ny, nx)
    - x: coordenadas horizontais [m]
    - y: coordenadas verticais [m]
    - wavelength: comprimento de onda [m]
    - z: posição longitudinal [m]
    - phase: fase óptica [rad]
    - intensity: módulo quadrado do campo
"""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


def _validate_scalar(
    value: float,
    name: str,
    *,
    positive: bool = False,
) -> float:
    """Valida um parâmetro escalar real e finito."""

    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} deve ser um número real.")

    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} deve ser um número real.")

    result = float(value)

    if not np.isfinite(result):
        raise ValueError(f"{name} deve ser finito.")

    if positive and result <= 0:
        raise ValueError(f"{name} deve ser positivo.")

    return result


def _validate_axis(
    values: NDArray,
    name: str,
) -> NDArray[np.float64]:
    """
    Valida um vetor de coordenadas uniformemente espaçadas.

    Returns:
        Vetor independente, convertido para float64 e somente leitura.
    """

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


@dataclass(frozen=True, slots=True)
class OpticalField:
    """
    Representa um campo óptico complexo em um plano transversal.

    Attributes:
        data: Matriz complexa U(y, x), com formato (ny, nx).
        x: Coordenadas horizontais em metros.
        y: Coordenadas verticais em metros.
        wavelength: Comprimento de onda em metros.
        z: Posição longitudinal em metros.

    Notes:
        Os dados são armazenados em complex128.

        As matrizes e coordenadas são copiadas e protegidas contra
        modificações diretas. Transformações do campo devem produzir
        novas instâncias de OpticalField.

        A malha espacial deve ser uniformemente espaçada, condição
        necessária para os propagadores FFT iniciais.
    """

    data: NDArray[np.complex128]
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    wavelength: float
    z: float = 0.0

    intensity: NDArray[np.float64] = field(init=False)
    phase: NDArray[np.float64] = field(init=False)

    def __post_init__(self) -> None:
        """Valida e normaliza os dados do campo óptico."""

        raw_data = np.asarray(self.data)

        if not np.issubdtype(raw_data.dtype, np.number):
            raise TypeError("O campo óptico deve possuir dados numéricos.")

        if raw_data.ndim != 2:
            raise ValueError("O campo óptico deve ser uma matriz 2D.")

        data = np.array(raw_data, dtype=np.complex128, copy=True)

        if not np.all(np.isfinite(data)):
            raise ValueError("O campo óptico contém valores não finitos.")

        x = _validate_axis(self.x, "x")
        y = _validate_axis(self.y, "y")

        expected_shape = (y.size, x.size)

        if data.shape != expected_shape:
            raise ValueError(
                f"Dimensões incompatíveis: data possui formato "
                f"{data.shape}, mas o esperado é {expected_shape}."
            )

        wavelength = _validate_scalar(
            self.wavelength,
            "wavelength",
            positive=True,
        )

        z = _validate_scalar(self.z, "z")

        data.setflags(write=False)

        object.__setattr__(self, "data", data)
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "wavelength", wavelength)
        object.__setattr__(self, "z", z)

        intensity = np.abs(data) ** 2
        phase = np.angle(data)

        intensity.setflags(write=False)
        phase.setflags(write=False)

        object.__setattr__(self, "intensity", intensity)
        object.__setattr__(self, "phase", phase)

    @property
    def shape(self) -> tuple[int, int]:
        """Retorna as dimensões do campo (ny, nx)."""
        return self.data.shape

    @property
    def dx(self) -> float:
        """Retorna o espaçamento horizontal em metros."""
        return float(self.x[1] - self.x[0])

    @property
    def dy(self) -> float:
        """Retorna o espaçamento vertical em metros."""
        return float(self.y[1] - self.y[0])

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """
        Retorna os limites físicos da malha para visualização.

        Returns:
            (x_min, x_max, y_min, y_max), incluindo meia célula
            além dos centros dos pixels extremos.
        """

        return (
            float(self.x[0] - self.dx / 2),
            float(self.x[-1] + self.dx / 2),
            float(self.y[0] - self.dy / 2),
            float(self.y[-1] + self.dy / 2),
        )
