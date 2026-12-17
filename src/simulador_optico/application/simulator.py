"""Orquestra a execução de simulações ópticas."""

from simulador_optico.application.simulation_result import SimulationResult
from simulador_optico.domain.field import OpticalField
from simulador_optico.domain.optical_path import OpticalPath
from simulador_optico.physics.propagation.angular_spectrum import (
    propagate_angular_spectrum,
)


class Simulator:
    """Executa a propagação de um campo ao longo de um caminho óptico."""

    def simulate(
        self,
        initial_field: OpticalField,
        optical_path: OpticalPath,
    ) -> SimulationResult:
        """Executa a simulação até o último elemento óptico.

        Args:
            initial_field: Campo óptico no plano inicial.
            optical_path: Caminho contendo os elementos e suas posições.

        Returns:
            Resultado contendo o histórico completo da simulação.

        Raises:
            TypeError: Se os argumentos forem inválidos.
            ValueError: Se o campo inicial estiver depois do primeiro
                elemento óptico.
            RuntimeError: Se um elemento violar o contrato de apply().
        """
        if not isinstance(initial_field, OpticalField):
            raise TypeError("initial_field deve ser OpticalField.")

        if not isinstance(optical_path, OpticalPath):
            raise TypeError("optical_path deve ser OpticalPath.")

        first_position = optical_path.position_of(0)

        if initial_field.z > first_position:
            raise ValueError(
                "O campo inicial não pode estar depois do primeiro elemento."
            )

        current_field = initial_field
        field_history = [initial_field]

        for element, position in zip(
            optical_path.system,
            optical_path.positions,
            strict=True,
        ):
            target_position = float(position)
            distance = target_position - current_field.z

            if distance > 0:
                current_field = propagate_angular_spectrum(
                    current_field,
                    distance,
                )

            current_field = element.apply(current_field)

            if not isinstance(current_field, OpticalField):
                raise RuntimeError(
                    "O elemento óptico deve retornar uma instância de OpticalField."
                )

            if (
                current_field.z != target_position
                or current_field.wavelength != initial_field.wavelength
                or not (
                    (current_field.x == initial_field.x).all()
                    and (current_field.y == initial_field.y).all()
                )
            ):
                raise RuntimeError(
                    "O elemento óptico modificou propriedades que "
                    "deveriam ser preservadas."
                )

            field_history.append(current_field)

        return SimulationResult(
            field_history=tuple(field_history),
        )
