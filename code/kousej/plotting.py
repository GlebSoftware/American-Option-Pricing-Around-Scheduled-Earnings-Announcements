"""Matplotlib style shared by every figure of the paper (vector PDF, consistent fonts/colors).

Colors follow a validated categorical palette (adjacent- and all-pairs color-vision-deficiency
checks pass for the first three slots): blue, orange, aqua; sequential ramps use one hue; text
and axes stay in neutral ink; series identity is never carried by color alone (legends/labels).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEXT_WIDTH_IN = 6.27          # A4, 1in margins
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def set_paper_style() -> None:
    """Set the matplotlib rcParams of every figure of the paper (fonts, colors, line widths, PDF output)."""
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.4, "legend.frameon": False, "legend.handlelength": 1.2,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


__all__ = ["set_paper_style", "SERIES", "INK", "INK2", "GRID", "SEQ_BLUE", "TEXT_WIDTH_IN", "plt"]
