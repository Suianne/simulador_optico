
"""Representação de uma sequência de planos de observação."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from simulador_optico.domain.observation_plane import ObservationPlane


@dataclass(frozen=True, slots=True, init=False)
class ObservationPath:
    """Define uma sequência ordenada de planos de observação."""

    _planes: tuple[ObservationPlane, ...]

    def __init__(
        self,
        planes: tuple[ObservationPlane, ...],
    ) -> None:
        """Inicializa a sequência de planos de observação.

        Args:
            planes: Planos de observação em ordem longitudinal.

        Raises:
            TypeError: Se algum plano for inválido.
            ValueError: Se a sequência estiver vazia ou desordenada.
        """
        planes_tuple = tuple(planes)

        if not planes_tuple:
            raise ValueError("A sequência de observação não pode estar vazia.")

        if not all(isinstance(plane, ObservationPlane) for plane in planes_tuple):
            raise TypeError("Todos os planos devem ser ObservationPlane.")

        positions = np.array([plane.z for plane in planes_tuple])

        if np.any(np.diff(positions) <= 0):
            raise ValueError(
                "As posições dos planos devem estar em ordem "
                "estritamente crescente."
            )

        object.__setattr__(self, "_planes", planes_tuple)

    @property
    def planes(self) -> tuple[ObservationPlane, ...]:
        """Retorna os planos de observação."""
        return self._planes

    @property
    def positions(self) -> NDArray[np.float64]:
        """Retorna as posições longitudinais dos planos."""
        positions = np.array(
            [plane.z for plane in self._planes],
            dtype=np.float64,
        )
        positions.setflags(write=False)
        return positions

    @property
    def count(self) -> int:
        """Retorna a quantidade de planos de observação."""
        return len(self._planes)

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> ObservationPlane:
        return self._planes[index]

    def __iter__(self) -> Iterator[ObservationPlane]:
        return iter(self._planes)
