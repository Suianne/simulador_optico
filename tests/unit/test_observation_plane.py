
"""Testes unitários de ObservationPlane."""

import pytest

from simulador_optico.domain.observation_plane import ObservationPlane


def test_observation_plane_accepts_valid_position() -> None:
    plane = ObservationPlane(z=0.5)

    assert plane.z == 0.5


def test_observation_plane_converts_integer_position_to_float() -> None:
    plane = ObservationPlane(z=2)

    assert plane.z == 2.0
    assert isinstance(plane.z, float)


def test_observation_plane_accepts_zero_position() -> None:
    plane = ObservationPlane(z=0.0)

    assert plane.z == 0.0


@pytest.mark.parametrize("z", [-1.0, -0.5])
def test_observation_plane_rejects_negative_position(z: float) -> None:
    with pytest.raises(ValueError, match="não pode ser negativa"):
        ObservationPlane(z=z)


@pytest.mark.parametrize("z", [float("nan"), float("inf"), float("-inf")])
def test_observation_plane_rejects_non_finite_position(z: float) -> None:
    with pytest.raises(ValueError, match="deve ser finita"):
        ObservationPlane(z=z)


@pytest.mark.parametrize("z", ["0.5", None, complex(1, 2), True, False])
def test_observation_plane_rejects_invalid_types(z: object) -> None:
    with pytest.raises(TypeError, match="valor numérico real"):
        ObservationPlane(z=z)  # type: ignore[arg-type]


def test_observation_plane_is_immutable() -> None:
    plane = ObservationPlane(z=0.5)

    with pytest.raises(AttributeError):
        plane.z = 1.0  # type: ignore[misc]
