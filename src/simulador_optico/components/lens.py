"""
Componente físico de uma lente fina ideal.
"""

from dataclasses import dataclass

import numpy as np

from simulador_optico.domain.field import OpticalField
from simulador_optico.domain.optical_element import OpticalElement
from simulador_optico.physics.operators.thin_lens import thin_lens_phase


@dataclass(frozen=True, slots=True)
class ThinLens(OpticalElement):
    """
    Representa uma lente fina ideal.

    Attributes:
        focal_length: Distância focal em metros.
        center_x: Coordenada horizontal do centro óptico [m].
        center_y: Coordenada vertical do centro óptico [m].
    """

    focal_length: float
    center_x: float = 0.0
    center_y: float = 0.0

    def __post_init__(self) -> None:
        """Valida os parâmetros físicos da lente."""

        for value, name in (
            (self.focal_length, "focal_length"),
            (self.center_x, "center_x"),
            (self.center_y, "center_y"),
        ):
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise TypeError(f"{name} deve ser um número real.")

            if not np.isfinite(value):
                raise ValueError(f"{name} deve ser finito.")

        if self.focal_length == 0:
            raise ValueError("A distância focal não pode ser zero.")

        object.__setattr__(self, "focal_length", float(self.focal_length))
        object.__setattr__(self, "center_x", float(self.center_x))
        object.__setattr__(self, "center_y", float(self.center_y))

    def apply(self, optical_field: OpticalField) -> OpticalField:
        """
        Aplica a fase da lente ao campo óptico.

        Returns:
            Novo campo óptico após a interação com a lente.
        """

        phase = thin_lens_phase(
            optical_field=optical_field,
            focal_length=self.focal_length,
            center_x=self.center_x,
            center_y=self.center_y,
        )

        transformed_data = optical_field.data * np.exp(1j * phase)

        return OpticalField(
            data=transformed_data,
            x=optical_field.x,
            y=optical_field.y,
            wavelength=optical_field.wavelength,
            z=optical_field.z,
        )
