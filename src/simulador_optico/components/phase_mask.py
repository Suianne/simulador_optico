"""Componente óptico de máscara de fase."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from simulador_optico.domain.field import OpticalField
from simulador_optico.domain.optical_element import OpticalElement
from simulador_optico.physics.operators.phase_mask import (
    apply_phase_mask,
)


@dataclass(frozen=True, slots=True)
class PhaseMask(OpticalElement):
    """Máscara óptica que aplica uma distribuição espacial de fase."""

    phase: NDArray[np.float64] = field(repr=False)

    def __post_init__(self) -> None:
        phase_array = np.asarray(self.phase)

        if np.iscomplexobj(phase_array):
            raise TypeError("A distribuição de fase deve ser real.")

        if not np.issubdtype(phase_array.dtype, np.number):
            raise TypeError("A distribuição de fase deve ser numérica.")

        if phase_array.ndim != 2:
            raise ValueError("A distribuição de fase deve ser bidimensional.")

        if phase_array.size == 0:
            raise ValueError("A distribuição de fase não pode ser vazia.")

        if not np.all(np.isfinite(phase_array)):
            raise ValueError("A distribuição de fase deve conter valores finitos.")

        phase_copy = np.array(
            phase_array,
            dtype=np.float64,
            copy=True,
        )
        phase_copy.setflags(write=False)

        object.__setattr__(self, "phase", phase_copy)

    def apply(self, optical_field: OpticalField) -> OpticalField:
        """Aplica a máscara ao campo óptico.

        Parameters
        ----------
        optical_field : OpticalField
            Campo óptico de entrada.

        Returns
        -------
        OpticalField
            Novo campo óptico com a fase modificada.

        Raises
        ------
        ValueError
            Se a máscara possuir dimensões diferentes das do campo.
        """
        if self.phase.shape != optical_field.shape:
            raise ValueError(
                "A máscara de fase deve possuir as mesmas dimensões do campo óptico."
            )

        transmission = apply_phase_mask(self.phase)

        return OpticalField(
            data=optical_field.data * transmission,
            x=optical_field.x,
            y=optical_field.y,
            wavelength=optical_field.wavelength,
            z=optical_field.z,
        )
