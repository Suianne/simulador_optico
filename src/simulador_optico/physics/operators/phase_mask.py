"""Operadores físicos para aplicação de máscaras de fase."""

from numbers import Real

import numpy as np
from numpy.typing import NDArray


def apply_phase_mask(
    phase: NDArray[np.float64],
) -> NDArray[np.complex128]:
    """Converte uma distribuição de fase em uma transmissão complexa.

    A transmissão é definida por:

        T(x, y) = exp(1j * phase(x, y))

    Parameters
    ----------
    phase : NDArray[np.float64]
        Distribuição espacial de fase em radianos.

    Returns
    -------
    NDArray[np.complex128]
        Distribuição complexa de transmissão.

    Raises
    ------
    TypeError
        Se a entrada não for uma matriz real numérica.
    ValueError
        Se a matriz for vazia, não bidimensional ou possuir
        valores não finitos.
    """
    phase_array = np.asarray(phase)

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

    return np.asarray(
        np.exp(1j * phase_array),
        dtype=np.complex128,
    )
