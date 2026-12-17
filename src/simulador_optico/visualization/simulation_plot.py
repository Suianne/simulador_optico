"""Visualização da evolução dos campos em uma simulação."""

from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from simulador_optico.application.simulation_result import SimulationResult
from simulador_optico.visualization.styles import (
    DEFAULT_INTENSITY_CMAP,
    DEFAULT_PHASE_CMAP,
    PHASE_LIMITS,
    SpatialUnit,
    get_coordinates,
    get_unit_label,
)

FieldQuantity = Literal["intensity", "phase"]


def plot_simulation_history(
    result: SimulationResult,
    *,
    quantity: FieldQuantity = "intensity",
    unit: SpatialUnit = "mm",
    cmap: str | None = None,
    shared_scale: bool = True,
) -> Figure:
    """Representa a evolução dos campos ópticos da simulação."""

    if not isinstance(result, SimulationResult):
        raise TypeError("result deve ser uma instância de SimulationResult.")

    if quantity not in ("intensity", "phase"):
        raise ValueError("quantity deve ser 'intensity' ou 'phase'.")

    fields = result.field_history

    field_count = len(fields)
    columns = min(field_count, 3)
    rows = (field_count + columns - 1) // columns

    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(5 * columns, 4 * rows),
        squeeze=False,
    )

    unit_label = get_unit_label(unit)

    intensity_limits = None

    if quantity == "intensity":
        selected_cmap = cmap or DEFAULT_INTENSITY_CMAP
    else:
        selected_cmap = cmap or DEFAULT_PHASE_CMAP

    if quantity == "intensity" and shared_scale:
        intensity_limits = (
            min(np.min(optical_field.intensity) for optical_field in fields),
            max(np.max(optical_field.intensity) for optical_field in fields),
        )

    for optical_field, axis in zip(fields, axes.flat, strict=False):
        x, y = get_coordinates(optical_field, unit)

        if quantity == "intensity":
            data = optical_field.intensity
            image_options = {}
            colorbar_label = "Intensidade (u.a.)"
            title = "Intensidade"
        else:
            data = optical_field.phase
            image_options = {
                "vmin": PHASE_LIMITS[0],
                "vmax": PHASE_LIMITS[1],
            }
            colorbar_label = "Fase (rad)"
            title = "Fase"

        if intensity_limits is not None:
            image_options = {
                "vmin": intensity_limits[0],
                "vmax": intensity_limits[1],
            }

                
        image = axis.imshow(
            data,
            extent=(x[0], x[-1], y[0], y[-1]),
            origin="lower",
            aspect="equal",
            cmap=selected_cmap,
            **image_options,
        )

        axis.set_title(f"{title} — z = {optical_field.z:.4g} m")
        axis.set_xlabel(f"x ({unit_label})")
        axis.set_ylabel(f"y ({unit_label})")

        figure.colorbar(
            image,
            ax=axis,
            label=colorbar_label,
        )

    # Remove os eixos excedentes da última linha.
    for axis in axes.flat[field_count:]:
        axis.remove()

    figure.suptitle(f"Evolução da simulação — {quantity}")
    figure.tight_layout()

    return figure
