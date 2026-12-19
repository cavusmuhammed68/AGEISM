"""Figure style and helpers. Panel tags are centred above each axes; descriptions live in the captions."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.cm import ScalarMappable

import config

PALETTE = {"age": "#B5381F", "blue": "#1F5C99", "teal": "#2A9D8F", "gold": "#E9A23B", "grey": "#6B7280",
           "violet": "#6A4C93", "green": "#4C8C4A", "light": "#E5E7EB"}
FAMILY_COLORS = ["#8C9BAE", "#D9A441", "#B5645A", "#2F7F79", "#5B3F8C", "#C9CED6"]


def setup_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 10, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
        "figure.dpi": 130, "savefig.dpi": config.FIG_DPI, "mathtext.default": "regular",
        "legend.frameon": False, "pdf.fonttype": 42,
    })


def panel_label(ax, text: str) -> None:
    """Tag such as (a) centred above the panel, outside the plotting area."""
    ax.set_title(text, loc="center", fontsize=10, fontweight="bold", pad=6)


def save_fig(fig, name: str) -> list[str]:
    config.ensure_dirs()
    paths = []
    for ext in config.FIG_FORMATS:
        p = config.FIG_DIR / f"{name}.{ext}"
        fig.savefig(p, dpi=config.FIG_DPI, bbox_inches="tight", facecolor="white")
        paths.append(str(p))
    plt.close(fig)
    return paths


def draw_map(ax, gdf, values: pd.Series, cmap, norm, edge: str = "white", lw: float = 0.35) -> None:
    """Choropleth of states; `values` is indexed by state code; missing states are drawn light grey."""
    vals = gdf["state"].map(values)
    colors = [cmap(norm(v)) if pd.notna(v) else "#DADDE2" for v in vals]
    gdf.plot(ax=ax, color=colors, edgecolor=edge, linewidth=lw)
    xmin, ymin, xmax, ymax = gdf.total_bounds
    ax.set_xlim(xmin - 5e4, xmax + 5e4)
    ax.set_ylim(ymin - 5e4, ymax + 5e4)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.grid(False)


def shared_colorbar(fig, axes, cmap, norm, label: str, orientation: str = "horizontal", shrink: float = 0.55,
                    pad: float = 0.04, ticks=None, fmt=None):
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axes, orientation=orientation, shrink=shrink, pad=pad, fraction=0.035, aspect=35,
                      ticks=ticks, format=fmt)
    cb.set_label(label, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_linewidth(0.5)
    return cb


def log_norm(vmin: float, vmax: float):
    return mcolors.LogNorm(vmin=vmin, vmax=vmax)


def diverging_norm(limit: float):
    return mcolors.TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
