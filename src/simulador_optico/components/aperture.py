"""Componente de abertura circular ideal."""

from dataclasses import dataclass

import numpy as np

from simulador_optico.domain.field import OpticalField
from simulador_optico.domain.optical_element import OpticalElement
from simulador_optico.physics.operators.aperture import (
    aperture_transmission,
)


@dataclass(frozen=True, slots=True)
class Aperture(OpticalElement):
    """Abertura circular ideal aplicada ao campo óptico."""

    radius: float
    center_x: float = 0.0
    center_y: float = 0.0

    def __post_init__(self) -> None:
        parameters = {
            "radius": self.radius,
            "center_x": self.center_x,
            "center_y": self.center_y,
        }

        for name, value in parameters.items():
            if isinstance(value, bool) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise TypeError(f"{name} deve ser um número real.")

            if not np.isfinite(value):
                raise ValueError(f"{name} deve ser finito.")

            object.__setattr__(self, name, float(value))

        if self.radius <= 0:
            raise ValueError("O raio da abertura deve ser positivo.")

    def apply(self, optical_field: OpticalField) -> OpticalField:
        """Aplica a transmissão da abertura ao campo óptico."""
        transmission = aperture_transmission(
            optical_field=optical_field,
            radius=self.radius,
            center_x=self.center_x,
            center_y=self.center_y,
        )

        transformed_data = optical_field.data * transmission

        return OpticalField(
            data=transformed_data,
            x=optical_field.x,
            y=optical_field.y,
            wavelength=optical_field.wavelength,
            z=optical_field.z,
        )
