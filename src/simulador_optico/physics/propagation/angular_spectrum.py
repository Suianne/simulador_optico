"""Propagação de campos ópticos pelo método do espectro angular."""

from numbers import Real

import numpy as np

from simulador_optico.domain.field import OpticalField


def _validate_distance(distance: float) -> float:
    """Valida a distância longitudinal de propagação."""
    if isinstance(distance, bool) or not isinstance(distance, Real):
        raise TypeError("distance deve ser um número real.")

    if not np.isfinite(distance):
        raise ValueError("distance deve ser finita.")

    if distance < 0:
        raise ValueError("distance não pode ser negativa.")

    return float(distance)


def propagate_angular_spectrum(
    optical_field: OpticalField,
    distance: float,
) -> OpticalField:
    """Propaga um campo óptico usando o método do espectro angular.

    A propagação considera componentes propagantes e evanescentes.
    A distância deve ser não negativa.

    Parameters
    ----------
    optical_field : OpticalField
        Campo óptico no plano inicial.
    distance : float
        Distância longitudinal de propagação, em metros.

    Returns
    -------
    OpticalField
        Novo campo óptico no plano de destino.
    """
    distance = _validate_distance(distance)

    ny, nx = optical_field.shape
    wavelength = optical_field.wavelength

    # Frequências espaciais em ciclos por metro.
    fx = np.fft.fftfreq(nx, d=optical_field.dx)
    fy = np.fft.fftfreq(ny, d=optical_field.dy)

    fx_mesh, fy_mesh = np.meshgrid(fx, fy, indexing="xy")

    # Números de onda transversais.
    k = 2.0 * np.pi / wavelength
    kx = 2.0 * np.pi * fx_mesh
    ky = 2.0 * np.pi * fy_mesh

    # A raiz complexa permite representar ondas evanescentes.
    kz_squared = k**2 - kx**2 - ky**2
    kz = np.sqrt(kz_squared.astype(np.complex128))

    # Função de transferência do espectro angular.
    transfer_function = np.exp(1j * kz * distance)

    # Transformação para o domínio das frequências espaciais.
    spectrum = np.fft.fft2(optical_field.data)

    # Propagação de cada componente espectral.
    propagated_spectrum = spectrum * transfer_function

    # Reconstrução do campo no plano de destino.
    propagated_data = np.fft.ifft2(propagated_spectrum)

    return OpticalField(
        data=propagated_data,
        x=optical_field.x,
        y=optical_field.y,
        wavelength=wavelength,
        z=optical_field.z + distance,
    )
