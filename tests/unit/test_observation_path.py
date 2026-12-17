
"""Testes unitários de ObservationPath."""

import numpy as np
import pytest

from simulador_optico.domain.observation_path import ObservationPath
from simulador_optico.domain.observation_plane import ObservationPlane


@pytest.fixture
def planes() -> tuple[ObservationPlane, ...]:
    return (
        ObservationPlane(z=0.1),
        ObservationPlane(z=0.3),
        ObservationPlane(z=0.5),
    )


def test_observation_path_accepts_valid_planes(
    planes: tuple[ObservationPlane, ...],
) -> None:
    path = ObservationPath(planes)

    assert path.count == 3
    assert len(path) == 3


def test_observation_path_preserves_plane_order(
    planes: tuple[ObservationPlane, ...],
) -> None:
    path = ObservationPath(planes)

    assert path.planes == planes


def test_observation_path_exposes_positions(
    planes: tuple[ObservationPlane, ...],
) -> None:
    path = ObservationPath(planes)

    np.testing.assert_array_equal(
        path.positions,
        np.array([0.1, 0.3, 0.5]),
    )


def test_observation_path_positions_are_read_only(
    planes: tuple[ObservationPlane, ...],
) -> None:
    path = ObservationPath(planes)

    with pytest.raises(ValueError):
        path.positions[0] = 0.2


def test_observation_path_supports_indexing(
    planes: tuple[ObservationPlane, ...],
) -> None:
    path = ObservationPath(planes)

    assert path[0] == planes[0]
    assert path[-1] == planes[-1]


def test_observation_path_supports_iteration(
    planes: tuple[ObservationPlane, ...],
) -> None:
    path = ObservationPath(planes)

    assert tuple(path) == planes


def test_observation_path_rejects_empty_sequence() -> None:
    with pytest.raises(ValueError, match="não pode estar vazia"):
        ObservationPath(())


def test_observation_path_rejects_invalid_elements() -> None:
    with pytest.raises(TypeError, match="ObservationPlane"):
        ObservationPath((ObservationPlane(z=0.1), "invalid"))  # type: ignore[arg-type]


def test_observation_path_rejects_duplicate_positions() -> None:
    planes = (
        ObservationPlane(z=0.1),
        ObservationPlane(z=0.1),
    )

    with pytest.raises(ValueError, match="estritamente crescente"):
        ObservationPath(planes)


def test_observation_path_rejects_unsorted_positions() -> None:
    planes = (
        ObservationPlane(z=0.3),
        ObservationPlane(z=0.1),
    )

    with pytest.raises(ValueError, match="estritamente crescente"):
        ObservationPath(planes)


def test_observation_path_is_immutable(
    planes: tuple[ObservationPlane, ...],
) -> None:
    path = ObservationPath(planes)

    with pytest.raises(AttributeError):
        path._planes = ()  # type: ignore[misc]
