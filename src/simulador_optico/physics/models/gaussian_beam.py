"""
Modelo analítico de feixe gaussiano fundamental TEM00.

Convenções:
    - Comprimento em metros.
    - Fase em radianos.
    - Campo complexo: U = A * exp(1j * phi).
    - Propagação compatível com a convenção do Angular Spectrum.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from simulador_optico.domain.coordinates import CartesianGrid
from simulador_optico.domain.field import OpticalField


@dataclass(frozen=True, slots=True)
class GaussianBeam:
    """
    Representa um feixe gaussiano fundamental TEM00.

    Attributes:
        w0: Raio da cintura do feixe [m].
        wavelength: Comprimento de onda [m].
        z0: Posição longitudinal da cintura [m].
        amplitude: Amplitude máxima na cintura.
    """

    w0: float
    wavelength: float
    z0: float = 0.0
    amplitude: float = 1.0

    def __post_init__(self) -> None:
        """Valida os parâmetros físicos do feixe."""

        parameters = {
            "w0": self.w0,
            "wavelength": self.wavelength,
            "z0": self.z0,
            "amplitude": self.amplitude,
        }

        for name, value in parameters.items():
            if isinstance(value, (bool, np.bool_)):
                raise TypeError(f"{name} deve ser um número real.")

            if not isinstance(
                value,
                (int, float, np.integer, np.floating),
            ):
                raise TypeError(f"{name} deve ser um número real.")

            if not np.isfinite(value):
                raise ValueError(f"{name} deve ser finito.")

        if self.w0 <= 0:
            raise ValueError("w0 deve ser positivo.")

        if self.wavelength <= 0:
            raise ValueError("wavelength deve ser positivo.")

        if self.amplitude < 0:
            raise ValueError("amplitude não pode ser negativa.")

        object.__setattr__(self, "w0", float(self.w0))
        object.__setattr__(self, "wavelength", float(self.wavelength))
        object.__setattr__(self, "z0", float(self.z0))
        object.__setattr__(self, "amplitude", float(self.amplitude))

    @property
    def rayleigh_range(self) -> float:
        """Retorna o comprimento de Rayleigh [m]."""

        return np.pi * self.w0**2 / self.wavelength

    def beam_radius(self, z: float) -> float:
        """Calcula o raio do feixe na posição z [m]."""

        distance = z - self.z0
        normalized_distance = distance / self.rayleigh_range

        return float(
             self.w0 * np.sqrt(1.0 + normalized_distance**2)
        )

    def radius_of_curvature(self, z: float) -> float:
        """Calcula o raio de curvatura da frente de onda [m]."""

        distance = z - self.z0

        if distance == 0.0:
            return float("inf")

        rayleigh = self.rayleigh_range

        return distance * (1.0 + (rayleigh / distance) ** 2)

    def gouy_phase(self, z: float) -> float:
        """Calcula a fase de Gouy [rad]."""

        distance = z - self.z0

        return float(np.arctan(distance / self.rayleigh_range))

    def generate_field(
        self,
        grid: CartesianGrid,
        z: float,
    ) -> OpticalField:
        """
        Gera o campo complexo gaussiano em uma malha transversal.

        Args:
            grid: Malha cartesiana de observação.
            z: Posição longitudinal de observação [m].

        Returns:
            OpticalField correspondente ao feixe na posição z.
        """

        if isinstance(z, (bool, np.bool_)) or not isinstance(
            z,
            (int, float, np.integer, np.floating),
        ):
            raise TypeError("z deve ser um número real.")

        if not np.isfinite(z):
            raise ValueError("z deve ser finito.")

        z = float(z)

        x_mesh, y_mesh = grid.mesh
        radius_squared = x_mesh**2 + y_mesh**2

        distance = z - self.z0
        k = 2.0 * np.pi / self.wavelength

        beam_radius = self.beam_radius(z)
        curvature = self.radius_of_curvature(z)
        gouy = self.gouy_phase(z)

        amplitude = (
            self.amplitude
            * self.w0
            / beam_radius
            * np.exp(-radius_squared / beam_radius**2)
        )

        curvature_phase = np.zeros_like(radius_squared)

        if np.isfinite(curvature):
            curvature_phase = k * radius_squared / (2.0 * curvature)

        phase = k * distance + curvature_phase - gouy

        data = np.asarray(
            amplitude * np.exp(1j * phase),
            dtype=np.complex128,
        )

        return OpticalField(
            data=data,
            x=grid.x,
            y=grid.y,
            wavelength=self.wavelength,
            z=z,
        )
