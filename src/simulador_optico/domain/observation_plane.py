
"""Representação de um plano de observação óptica."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class ObservationPlane:
    """Define uma posição longitudinal para observar um campo óptico."""

    z: float

    def __post_init__(self) -> None:
        """Valida a posição longitudinal do plano."""

        if isinstance(self.z, bool) or not isinstance(self.z, (int, float)):
            raise TypeError("A posição z deve ser um valor numérico real.")

        if not np.isfinite(self.z):
            raise ValueError("A posição z deve ser finita.")

        if self.z < 0:
            raise ValueError("A posição z não pode ser negativa.")

        object.__setattr__(self, "z", float(self.z))
