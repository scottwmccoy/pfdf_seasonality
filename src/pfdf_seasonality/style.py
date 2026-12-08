"""Shared figure style: colorblind-safe palette, season colors, map framing.

The Okabe-Ito palette and the matplotlib rcParams block were identical in all
eight plotting scripts; the season colors and the western-US map extent were
repeated alongside them. Import ``apply()`` at the top of a plotting script
instead of pasting the block.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from .paths import ensure_dirs
from cycler import cycler

__all__ = ["OKABE_ITO", "SEASON_COLOR", "C_INTENSE", "C_WET", "C_SAME", "C_DIFF",
           "WEST_EXTENT", "MONTH_INITIALS", "apply", "frame_map", "map_ticks", "save_panel"]

# Okabe & Ito (2008), the standard colorblind-safe categorical set.
OKABE_ITO = ['#E69F00', '#56B4E9', '#009E73', '#F0E442',
             '#0072B2', '#D55E00', '#CC79A7', '#000000']

SEASON_COLOR = {"DJF": "#56B4E9", "MAM": "#009E73",
                "JJA": "#E69F00", "SON": "#8B4513"}

C_INTENSE, C_WET = "#009E73", "#CC79A7"     # intensity model vs amount model
C_SAME, C_DIFF = "#DDD8CE", "#D55E00"       # agreement maps

WEST_EXTENT = (-125.5, -101.5, 30.5, 49.6)  # lon0, lon1, lat0, lat1
MONTH_INITIALS = list("JFMAMJJASOND")


def apply(dpi: int = 130, savefig_dpi: int = 200, font_size: int = 9) -> None:
    """Set the project's matplotlib defaults. Call once, at import time.

    Also creates the output directories. Every figure-producing script in the
    project calls this, and `report.tee` does the same for report writers, so
    between them a clean data tree gains its `results/` folders before anything
    tries to save into one. `paths.ensure_dirs` was previously defined and
    never called, so six scripts did their work and then died on `savefig`.
    """
    ensure_dirs()
    plt.rcParams['axes.prop_cycle'] = cycler(color=OKABE_ITO)
    plt.rcParams['image.cmap'] = 'viridis'
    plt.rcParams.update({
        'figure.dpi': dpi,
        'savefig.dpi': savefig_dpi,
        'font.size': font_size,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })


def frame_map(ax, states, title, extent=WEST_EXTENT, aspect=1 / 0.75):
    """Draw state boundaries, set the western-US extent, and title the panel."""
    states.boundary.plot(ax=ax, linewidth=0.4, color="0.25", zorder=5)
    ax.set_xlim(*extent[:2])
    ax.set_ylim(*extent[2:])
    ax.set_aspect(aspect)
    ax.set_title(title, fontsize=9, loc="left", fontweight="bold")
    map_ticks(ax)
    return ax


def map_ticks(ax, step: float = 5.0, size: float = 6.5) -> None:
    """Small longitude and latitude ticks on a map drawn in degrees.

    Ticks every ``step`` degrees inside the current limits, so set the extent
    first. Ticks on all four sides, labels on the left and bottom only, and a
    full frame.
    """
    def ticks(lo, hi):
        return np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)

    def lon(v, _):
        return f"{abs(v):g}°{'W' if v < 0 else 'E' if v > 0 else ''}"

    def lat(v, _):
        return f"{abs(v):g}°{'S' if v < 0 else 'N' if v > 0 else ''}"

    ax.set_xticks(ticks(*sorted(ax.get_xlim())))
    ax.set_yticks(ticks(*sorted(ax.get_ylim())))
    ax.xaxis.set_major_formatter(FuncFormatter(lon))
    ax.yaxis.set_major_formatter(FuncFormatter(lat))
    ax.tick_params(which="major", direction="out", length=2.5, width=0.5, pad=1.5,
                   labelsize=size, colors="0.2", top=True, right=True,
                   labeltop=False, labelright=False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
        sp.set_color("0.2")


def save_panel(fig, ax, path, pad_inches: float = 0.03, **kwargs) -> None:
    """Save one axes of a multi-panel figure as its own image.

    Every other axes (colorbars included), the figure legends and the suptitle
    are hidden for the save and restored afterwards, so nothing from a
    neighboring panel bleeds in and the panel is cut at its own extent rather
    than at pixel coordinates that move whenever the layout does.
    """
    others = [a for a in fig.axes if a is not ax] + list(fig.legends)
    if getattr(fig, "_suptitle", None) is not None:
        others.append(fig._suptitle)
    shown = [o.get_visible() for o in others]
    for o in others:
        o.set_visible(False)
    try:
        fig.savefig(path, bbox_inches="tight", pad_inches=pad_inches, **kwargs)
    finally:
        for o, v in zip(others, shown):
            o.set_visible(v)
