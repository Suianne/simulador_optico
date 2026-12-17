"""Visualização de campos ópticos."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from simulador_optico.domain.field import OpticalField
from simulador_optico.visualization.styles import (
    DEFAULT_INTENSITY_CMAP,
    DEFAULT_PHASE_CMAP,
    PHASE_LIMITS,
    SpatialUnit,
    get_coordinates,
    get_unit_label,
)


def plot_intensity(
    optical_field: OpticalField,
    *,
    unit: SpatialUnit = "mm",
    cmap: str = DEFAULT_INTENSITY_CMAP,
) -> Figure:
    """Gera o mapa bidimensional de intensidade do campo óptico."""

    x, y = get_coordinates(optical_field, unit)
    unit_label = get_unit_label(unit)

    figure, axis = plt.subplots()

    image = axis.imshow(
        optical_field.intensity,
        extent=(x[0], x[-1], y[0], y[-1]),
        origin="lower",
        aspect="equal",
        cmap=cmap,
    )

    axis.set_title(f"Intensidade — z = {optical_field.z:.4g} m")
    axis.set_xlabel(f"x ({unit_label})")
    axis.set_ylabel(f"y ({unit_label})")

    figure.colorbar(image, ax=axis, label="Intensidade (u.a.)")
    figure.tight_layout()

    return figure


def plot_phase(
    optical_field: OpticalField,
    *,
    unit: SpatialUnit = "mm",
    cmap: str = DEFAULT_PHASE_CMAP,
) -> Figure:
    """Gera o mapa bidimensional de fase do campo óptico."""

    x, y = get_coordinates(optical_field, unit)
    unit_label = get_unit_label(unit)

    figure, axis = plt.subplots()

    image = axis.imshow(
        optical_field.phase,
        extent=(x[0], x[-1], y[0], y[-1]),
        origin="lower",
        aspect="equal",
        cmap=cmap,
        vmin=PHASE_LIMITS[0],
        vmax=PHASE_LIMITS[1],
    )

    axis.set_title(f"Fase — z = {optical_field.z:.4g} m")
    axis.set_xlabel(f"x ({unit_label})")
    axis.set_ylabel(f"y ({unit_label})")

    figure.colorbar(
        image,
        ax=axis,
        label="Fase (rad)",
        ticks=[PHASE_LIMITS[0], 0, PHASE_LIMITS[1]],
    )

    figure.tight_layout()

    return figure


def plot_field(
    optical_field: OpticalField,
    *,
    unit: SpatialUnit = "mm",
    intensity_cmap: str = "inferno",
    phase_cmap: str = "twilight",
) -> Figure:
    """Gera uma figura combinando intensidade e fase."""

    x, y = get_coordinates(optical_field, unit)
    unit_label = get_unit_label(unit)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))

    intensity_image = axes[0].imshow(
        optical_field.intensity,
        extent=(x[0], x[-1], y[0], y[-1]),
        origin="lower",
        aspect="equal",
        cmap=intensity_cmap,
    )

    axes[0].set_title("Intensidade")
    axes[0].set_xlabel(f"x ({unit_label})")
    axes[0].set_ylabel(f"y ({unit_label})")

    figure.colorbar(
        intensity_image,
        ax=axes[0],
        label="Intensidade (u.a.)",
    )

    phase_image = axes[1].imshow(
        optical_field.phase,
        extent=(x[0], x[-1], y[0], y[-1]),
        origin="lower",
        aspect="equal",
        cmap=phase_cmap,
        vmin=-np.pi,
        vmax=np.pi,
    )

    axes[1].set_title("Fase")
    axes[1].set_xlabel(f"x ({unit_label})")
    axes[1].set_ylabel(f"y ({unit_label})")

    figure.colorbar(
        phase_image,
        ax=axes[1],
        label="Fase (rad)",
        ticks=[-np.pi, 0, np.pi],
    )

    figure.suptitle(f"Campo óptico — z = {optical_field.z:.4g} m")
    figure.tight_layout()

    return figure
