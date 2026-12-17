"""Representação do caminho longitudinal de um sistema óptico."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from simulador_optico.domain.optical_system import OpticalSystem


@dataclass(frozen=True, slots=True, init=False)
class OpticalPath:
    """Define as posições longitudinais dos elementos de um sistema."""

    system: OpticalSystem
    _positions: NDArray[np.float64]

    def __init__(
        self,
        system: OpticalSystem,
        positions: NDArray[np.float64],
    ) -> None:
        """Inicializa o caminho óptico.

        Args:
            system: Sistema óptico cujos elementos serão posicionados.
            positions: Posições longitudinais em metros.

        Raises:
            TypeError: Se o sistema ou as posições forem inválidos.
            ValueError: Se as posições não forem válidas.
        """
        if not isinstance(system, OpticalSystem):
            raise TypeError("system deve ser uma instância de OpticalSystem.")

        positions_array = np.asarray(positions, dtype=np.float64)

        if positions_array.ndim != 1:
            raise ValueError("As posições devem formar um vetor unidimensional.")

        if positions_array.size != system.count:
            raise ValueError("Deve existir exatamente uma posição para cada elemento.")

        if not np.all(np.isfinite(positions_array)):
            raise ValueError("As posições devem ser finitas.")

        if np.any(positions_array < 0):
            raise ValueError("As posições não podem ser negativas.")

        if np.any(np.diff(positions_array) <= 0):
            raise ValueError("As posições devem estar em ordem estritamente crescente.")

        positions_array = positions_array.copy()
        positions_array.setflags(write=False)

        object.__setattr__(self, "system", system)
        object.__setattr__(self, "_positions", positions_array)

    @property
    def positions(self) -> NDArray[np.float64]:
        """Retorna as posições longitudinais dos elementos."""
        return self._positions

    def position_of(self, index: int) -> float:
        """Retorna a posição longitudinal de um elemento."""
        return float(self._positions[index])

    @property
    def distances(self) -> NDArray[np.float64]:
        """Retorna as distâncias entre elementos consecutivos."""
        distances = np.diff(self._positions)
        distances.setflags(write=False)
        return distances
