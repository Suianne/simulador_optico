"""Modelos para formação de imagens em sistemas ópticos paraxiais."""

from dataclasses import dataclass

import numpy as np

from simulador_optico.physics.models.abcd import ABCDMatrix


@dataclass(frozen=True, slots=True)
class ImageFormation:
    """Representa a formação de imagem por um sistema óptico ABCD.

    A matriz representa a transformação entre o plano do objeto
    e o plano de saída do sistema.

    A formação de imagem nítida ocorre quando B = 0.
    Nesse caso, a ampliação transversal é dada por A.
    """

    matrix: ABCDMatrix

    def __post_init__(self) -> None:
        """Valida os parâmetros do modelo."""
        if not isinstance(self.matrix, ABCDMatrix):
            raise TypeError("matrix deve ser uma instância de ABCDMatrix.")

    @property
    def is_conjugate(self) -> bool:
        """Indica se os planos de entrada e saída são conjugados."""
        return bool(np.isclose(self.matrix.B, 0.0, atol=1e-12, rtol=0.0))

    @property
    def magnification(self) -> float:
        """Retorna a ampliação transversal do sistema.

        Raises:
            ValueError: Se os planos não forem conjugados.
        """
        if not self.is_conjugate:
            raise ValueError(
                "Não existe formação de imagem nítida: os planos não são conjugados."
            )

        return self.matrix.A

    @property
    def is_upright(self) -> bool:
        """Indica se a imagem é direita."""
        return self.magnification > 0.0

    @property
    def is_inverted(self) -> bool:
        """Indica se a imagem é invertida."""
        return self.magnification < 0.0

    @property
    def is_magnified(self) -> bool:
        """Indica se a imagem é maior que o objeto."""
        return abs(self.magnification) > 1.0

    @property
    def is_reduced(self) -> bool:
        """Indica se a imagem é menor que o objeto."""
        return abs(self.magnification) < 1.0

    @property
    def is_same_size(self) -> bool:
        """Indica se a imagem possui o mesmo tamanho do objeto."""
        return bool(np.isclose(abs(self.magnification), 1.0))

    @property
    def image_distance(self) -> float:
        """Calcula a distância algébrica até o plano de imagem.

        Uma distância positiva representa uma imagem real;
        uma distância negativa representa uma imagem virtual.

        Raises:
            ValueError: Se a imagem estiver no infinito.
        """
        if np.isclose(self.matrix.D, 0.0, atol=1e-12, rtol=0.0):
            raise ValueError("A imagem está no infinito paraxial.")

        return -self.matrix.B / self.matrix.D

    @property
    def image_magnification(self) -> float:
        """Calcula a ampliação no plano conjugado."""
        distance = self.image_distance
        return self.matrix.A + distance * self.matrix.C

    @property
    def is_real_image(self) -> bool:
        """Indica se a imagem é real."""
        return self.image_distance > 0.0

    @property
    def is_virtual_image(self) -> bool:
        """Indica se a imagem é virtual."""
        return self.image_distance < 0.0
