"""Testes unitários da visualização de campos ópticos."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from simulador_optico.domain.field import OpticalField
from simulador_optico.visualization import (
    plot_field,
    plot_intensity,
    plot_phase,
)


@pytest.fixture
def optical_field() -> OpticalField:
    """Cria um campo óptico para os testes."""

    coordinates = np.linspace(-0.005, 0.005, 101)

    x, y = np.meshgrid(coordinates, coordinates)

    data = np.exp(-(x**2 + y**2) / (0.001**2)).astype(np.complex128)

    return OpticalField(
        data=data,
        x=coordinates,
        y=coordinates,
        wavelength=632.8e-9,
        z=0.1,
    )


def test_plot_intensity_returns_figure(optical_field):
    figure = plot_intensity(optical_field)

    assert isinstance(figure, Figure)
    assert len(figure.axes) == 2

    plt.close(figure)


def test_plot_phase_returns_figure(optical_field):
    figure = plot_phase(optical_field)

    assert isinstance(figure, Figure)
    assert len(figure.axes) == 2

    plt.close(figure)


def test_plot_field_returns_figure(optical_field):
    figure = plot_field(optical_field)

    assert isinstance(figure, Figure)
    assert len(figure.axes) == 4

    plt.close(figure)


def test_intensity_plot_preserves_physical_values(optical_field):
    figure = plot_intensity(optical_field)

    plotted_data = figure.axes[0].images[0].get_array()

    assert np.allclose(
        plotted_data,
        optical_field.intensity,
    )

    plt.close(figure)


def test_phase_plot_uses_radian_limits(optical_field):
    figure = plot_phase(optical_field)

    image = figure.axes[0].images[0]

    assert image.get_clim() == pytest.approx((-np.pi, np.pi))

    plt.close(figure)


def test_plot_uses_micrometer_coordinates(optical_field):
    figure = plot_intensity(
        optical_field,
        unit="um",
    )

    extent = figure.axes[0].images[0].get_extent()

    assert extent == pytest.approx((-5000, 5000, -5000, 5000))

    plt.close(figure)
