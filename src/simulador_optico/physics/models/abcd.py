"""Modelos matriciais ABCD para sistemas ópticos paraxiais."""

from dataclasses import dataclass
from numbers import Real

import numpy as np


def _validate_coefficient(value: float, name: str) -> float:
    """Valida um coeficiente real e finito."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} deve ser um número real.")

    if not np.isfinite(value):
        raise ValueError(f"{name} deve ser finito.")

    return float(value)


def _validate_positive_distance(value: float, name: str) -> float:
    """Valida uma distância ou distância focal positiva."""
    result = _validate_coefficient(value, name)

    if result <= 0.0:
        raise ValueError(f"{name} deve ser positivo.")

    return result


@dataclass(frozen=True, slots=True)
class ABCDMatrix:
    """Representa uma matriz de transferência óptica paraxial.

    A transformação de raios segue a convenção:

        [y2]   [A B] [y1]
        [u2] = [C D] [u1]

    Onde y é a altura transversal e u é o ângulo paraxial
    em um meio homogêneo.

    As unidades dos coeficientes são:
        A, D: adimensionais
        B: metros
        C: inverso de metros
    """

    A: float
    B: float
    C: float
    D: float

    def __post_init__(self) -> None:
        """Valida e normaliza os coeficientes."""
        for name in ("A", "B", "C", "D"):
            value = _validate_coefficient(
                getattr(self, name),
                name,
            )
            object.__setattr__(self, name, value)

    @classmethod
    def free_space(cls, distance: float) -> "ABCDMatrix":
        """Cria a matriz de propagação em espaço livre."""
        d = _validate_coefficient(distance, "distance")

        if d < 0.0:
            raise ValueError("distance não pode ser negativa.")

        return cls(
            A=1.0,
            B=d,
            C=0.0,
            D=1.0,
        )

    @classmethod
    def thin_lens(cls, focal_length: float) -> "ABCDMatrix":
        """Cria a matriz de uma lente fina ideal."""
        f = _validate_coefficient(focal_length, "focal_length")

        if f == 0.0:
            raise ValueError("focal_length não pode ser zero.")

        return cls(
            A=1.0,
            B=0.0,
            C=-1.0 / f,
            D=1.0,
        )

    @property
    def determinant(self) -> float:
        """Retorna o determinante da matriz."""
        return self.A * self.D - self.B * self.C

    def compose(self, other: "ABCDMatrix") -> "ABCDMatrix":
        """Compõe sistemas: primeiro other, depois self.

        Se o feixe atravessa other e depois self,
        a matriz resultante é self @ other.
        """
        if not isinstance(other, ABCDMatrix):
            raise TypeError("other deve ser uma ABCDMatrix.")

        return ABCDMatrix(
            A=self.A * other.A + self.B * other.C,
            B=self.A * other.B + self.B * other.D,
            C=self.C * other.A + self.D * other.C,
            D=self.C * other.B + self.D * other.D,
        )

    def transform_q(self, q: complex) -> complex:
        """Transforma o parâmetro complexo q de um feixe gaussiano."""
        if isinstance(q, bool) or not isinstance(q, (Real, complex)):
            raise TypeError("q deve ser um número real ou complexo.")

        q_value = complex(q)

        if not np.isfinite(q_value.real) or not np.isfinite(q_value.imag):
            raise ValueError("q deve possuir partes finitas.")

        denominator = self.C * q_value + self.D

        if denominator == 0.0:
            raise ValueError("Transformação de q indefinida.")

        return complex((self.A * q_value + self.B) / denominator)
