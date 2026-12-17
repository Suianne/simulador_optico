"""Representação dos resultados de uma simulação óptica."""

from dataclasses import dataclass

from simulador_optico.domain.field import OpticalField


@dataclass(frozen=True, slots=True)
class SimulationResult:
    """Armazena os campos ópticos produzidos durante uma simulação."""

    field_history: tuple[OpticalField, ...]

    def __post_init__(self) -> None:
        """Valida e protege o histórico de campos ópticos."""

        history = tuple(self.field_history)

        if not history:
            raise ValueError("O histórico da simulação não pode estar vazio.")

        if not all(
            isinstance(optical_field, OpticalField) for optical_field in history
        ):
            raise TypeError("O histórico deve conter somente OpticalField.")

        object.__setattr__(self, "field_history", history)

    @property
    def initial_field(self) -> OpticalField:
        """Retorna o campo óptico inicial."""
        return self.field_history[0]

    @property
    def final_field(self) -> OpticalField:
        """Retorna o campo óptico final."""
        return self.field_history[-1]

    @property
    def field_count(self) -> int:
        """Retorna a quantidade de campos registrados."""
        return len(self.field_history)
