"""
Abstração dos elementos ópticos do simulador.

Define a interface comum para componentes que aplicam
transformações locais sobre um campo óptico.

A propagação em espaço livre e o posicionamento dos componentes
no sistema óptico não são responsabilidades deste módulo.
"""

from abc import ABC, abstractmethod

from simulador_optico.domain.field import OpticalField


class OpticalElement(ABC):
    """
    Classe abstrata base para elementos ópticos.

    Cada elemento deve implementar a operação apply(), recebendo
    um campo óptico e retornando o campo após sua interação local.

    Examples:
        Uma lente fina modifica a fase do campo.
        Uma abertura modifica sua amplitude.
        Um espelho deformável modifica sua fase refletida.
    """

    @abstractmethod
    def apply(self, optical_field: OpticalField) -> OpticalField:
        """
        Aplica a transformação óptica ao campo recebido.

        Args:
            optical_field: Campo óptico incidente no elemento.

        Returns:
            Novo campo óptico após a interação com o elemento.

        Notes:
            A implementação deve preservar a malha espacial,
            o comprimento de onda e a posição longitudinal do campo.

            O campo de entrada não deve ser modificado diretamente.
        """
        raise NotImplementedError
