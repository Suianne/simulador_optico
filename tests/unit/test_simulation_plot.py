"""Testes da visualização do histórico de simulação."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from simulador_optico.application.simulation_result import SimulationResult
from simulador_optico.domain.field import OpticalField
from simulador_optico.visualization import plot_simulation_history


@pytest.fixture
def simulation_result() -> SimulationResult:
    """Cria um histórico com três planos ópticos."""

    coordinates = np.linspace(-0.005, 0.005, 101)
    x, y = np.meshgrid(coordinates, coordinates)

    fields = []

    for z in (0.0, 0.1, 0.2):
        amplitude = np.exp(-(x**2 + y**2) / (0.001 + z * 0.002) ** 2)

        data = (amplitude * np.exp(1j * 2 * np.pi * z)).astype(np.complex128)

        fields.append(
            OpticalField(
                data=data,
                x=coordinates,
                y=coordinates,
                wavelength=632.8e-9,
                z=z,
            )
        )

    return SimulationResult(field_history=tuple(fields))


def test_plot_simulation_history_returns_figure(
    simulation_result,
):
    figure = plot_simulation_history(simulation_result)

    assert isinstance(figure, Figure)

    plt.close(figure)


def test_plot_simulation_history_displays_all_fields(
    simulation_result,
):
    figure = plot_simulation_history(simulation_result)

    visible_axes = [axis for axis in figure.axes if axis.images]

    assert len(visible_axes) == simulation_result.field_count

    plt.close(figure)


def test_plot_simulation_history_phase(
    simulation_result,
):
    figure = plot_simulation_history(
        simulation_result,
        quantity="phase",
    )

    visible_axes = [axis for axis in figure.axes if axis.images]

    assert len(visible_axes) == simulation_result.field_count

    for axis in visible_axes:
        assert axis.images[0].get_clim() == pytest.approx((-np.pi, np.pi))

    plt.close(figure)


def test_plot_simulation_history_rejects_invalid_quantity(
    simulation_result,
):
    with pytest.raises(ValueError):
        plot_simulation_history(
            simulation_result,
            quantity="invalid",
        )


def test_plot_simulation_history_rejects_invalid_result():
    with pytest.raises(TypeError):
        plot_simulation_history(object())


def test_intensity_plots_share_color_scale(
    simulation_result,
):
    figure = plot_simulation_history(
        simulation_result,
        quantity="intensity",
        shared_scale=True,
    )

    images = [axis.images[0] for axis in figure.axes if axis.images]

    limits = [image.get_clim() for image in images]

    assert all(limit == pytest.approx(limits[0]) for limit in limits)

    plt.close(figure)


def test_intensity_plots_allow_independent_scales(
    simulation_result,
):
    figure = plot_simulation_history(
        simulation_result,
        quantity="intensity",
        shared_scale=False,
    )

    images = [axis.images[0] for axis in figure.axes if axis.images]

    assert len(images) == simulation_result.field_count

    plt.close(figure)
