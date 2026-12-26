# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Text placed around a figure: point-offset rows below an axis, captions, group headers and the one legend strip.

Every placement is measured against the axes it belongs to, never a fraction guessed from the canvas, so a
longer label cannot be clipped by the save-time tight crop.
"""

from collections.abc import Sequence

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Annotation
from matplotlib.transforms import offset_copy

from hpcagent_bench.stats import labels

__all__ = ["below"]


def below(ax: Axes, fig: Figure, points: Sequence[tuple[float, str]], pad_pt: float = 4.0) -> list[Annotation]:
    """One annotation per ``(x, text)``, in a row ``pad_pt`` below the x axis. The offset is in points on the
    figure, so it stays the same distance no matter how tall the panel is."""
    if pad_pt < 0.0:
        raise ValueError(f"annotation pad {pad_pt} is negative")
    transform = offset_copy(ax.get_xaxis_transform(), fig=fig, x=0.0, y=-pad_pt, units="points")
    row = [
        ax.annotate(labels.title_case(text), xy=(x, 0.0), xycoords=transform, ha="center", va="top", annotation_clip=False)
        for x, text in points
    ]  # fmt: skip
    return row
