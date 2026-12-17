"""Organização dos elementos de um sistema óptico."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from simulador_optico.domain.optical_element import OpticalElement


@dataclass(frozen=True, slots=True, init=False)
class OpticalSystem:
    """Representa uma sequência ordenada de elementos ópticos."""

    _elements: tuple[OpticalElement, ...]

    def __init__(
        self,
        elements: Iterable[OpticalElement],
    ) -> None:
        """Inicializa o sistema óptico.

        Args:
            elements: Elementos ópticos na ordem de interação.

        Raises:
            ValueError: Se a sequência estiver vazia.
            TypeError: Se algum elemento não for OpticalElement.
        """
        elements_tuple = tuple(elements)

        if not elements_tuple:
            raise ValueError("O sistema óptico deve possuir pelo menos um elemento.")

        if not all(isinstance(element, OpticalElement) for element in elements_tuple):
            raise TypeError("Todos os elementos devem implementar OpticalElement.")

        object.__setattr__(self, "_elements", elements_tuple)

    @property
    def elements(self) -> tuple[OpticalElement, ...]:
        """Retorna os elementos na ordem definida."""
        return self._elements

    @property
    def count(self) -> int:
        """Retorna a quantidade de elementos."""
        return len(self._elements)

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> OpticalElement:
        return self._elements[index]

    def __iter__(self) -> Iterator[OpticalElement]:
        return iter(self._elements)
