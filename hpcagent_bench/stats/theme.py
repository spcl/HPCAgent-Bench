# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The resolved view of ``plotting`` and ``statistics`` figure code reads.

Nothing here is captured at import: every accessor calls :func:`hpcagent_bench.config.current` on the call, so a
run file, a scope or an override changes the look and the resampling of a figure drawn later in the same process.
Figure builders should hold a value returned by one of these functions for the duration of one draw, rather than
re-resolving it for every text artist.
"""

import pathlib

from hpcagent_bench import config, config_schema, paths
from hpcagent_bench.stats import cost

__all__ = [
    "bootstrap",
    "chrome",
    "confidence",
    "cost_card",
    "double_column_width",
    "dpi",
    "families",
    "figure_title_pt",
    "fonts_dir",
    "formats",
    "iclr_text_width",
    "iclr_wrap_width",
    "min_figure_title_pt",
    "min_interval_samples",
    "min_repetitions",
    "output_dir",
    "output_path",
    "placed_rtol",
    "plotting",
    "preview_dir",
    "print_body_height",
    "results_path",
    "single_column_width",
    "statistics",
    "tier",
    "type_scale_name",
]

#: Figure families whose type tier ``plotting.defaults`` names.
FIGURE_FAMILIES: tuple[str, ...] = ("efficacy", "kernel_runs", "kernel_speedups", "scaling")


def plotting() -> config_schema.Plotting:
    """The resolved ``plotting`` section."""
    return config.current().plotting


def statistics() -> config_schema.Statistics:
    """The resolved ``statistics`` section."""
    return config.current().statistics


def bootstrap() -> config_schema.Bootstrap:
    """The resolved bootstrap defaults."""
    return statistics().bootstrap


def chrome() -> config_schema.PlottingPalette:
    """The neutral chrome colours every figure shares."""
    return plotting().palette


def fonts_dir() -> pathlib.Path:
    """The bundled-fonts directory, resolved against the package tree at call time.

    A checkout and an installed wheel both hold the fonts under ``hpcagent_bench/stats/fonts``; an absolute
    configured path is used as written."""
    stated = pathlib.Path(plotting().fonts.files_dir)
    return stated if stated.is_absolute() else paths.TREE / stated


def families() -> tuple[str, str]:
    """``(text family, monospace family)`` as configured."""
    fonts = plotting().fonts
    return fonts.family, fonts.monospace


def type_scale_name(family: str) -> str:
    """The type tier configured for figure family ``family``; an unknown family is refused by name."""
    defaults = plotting().defaults
    match family:
        case "efficacy":
            return defaults.efficacy
        case "kernel_runs":
            return defaults.kernel_runs
        case "kernel_speedups":
            return defaults.kernel_speedups
        case "scaling":
            return defaults.scaling
        case "author" | "print":
            return family
        case _:
            raise ValueError(
                f"unknown figure family {family!r}; known: {', '.join((*FIGURE_FAMILIES, 'author', 'print'))}"
            )


def tier(family: str = "print") -> config_schema.PlottingTier:
    """The point sizes of figure family ``family`` (or a tier name directly)."""
    types = plotting().type
    name = type_scale_name(family)
    if name == "print":
        return types.print
    return types.author


def formats() -> tuple[str, ...]:
    """The suffixes :func:`hpcagent_bench.stats.style.save` writes unless a caller names its own."""
    return tuple(plotting().output.formats)


def dpi() -> float:
    """The dpi a figure is saved and measured at."""
    return plotting().output.dpi


def single_column_width() -> float:
    """The one-column placed width, in inches, from ``plotting.widths``."""
    return plotting().widths.single_column_in


def double_column_width() -> float:
    """The full-text placed width, in inches, from ``plotting.widths``."""
    return plotting().widths.double_column_in


def _anchored(stated: str) -> pathlib.Path:
    """A configured path: absolute as written, relative under the repository root."""
    path = pathlib.Path(stated)
    return path if path.is_absolute() else paths.repo_root() / path


def output_dir() -> pathlib.Path:
    """The root every figure is written under, resolved at call time."""
    return _anchored(plotting().output.dir)


def output_path(name: str) -> pathlib.Path:
    """``name`` under :func:`output_dir`; the default of a command's ``--out``."""
    return output_dir() / name


def results_path(name: str) -> pathlib.Path:
    """``name`` beside the plots directory: the default ``--table`` path of a figure command."""
    return output_dir().parent / name


def preview_dir() -> pathlib.Path | None:
    """The PNG-preview directory, or ``None`` when the configured path is empty."""
    stated = plotting().output.preview_dir
    return _anchored(stated) if stated else None


def confidence() -> float:
    """The confidence of every reported interval: ``1 - statistics.alpha``."""
    return 1.0 - statistics().alpha


def cost_card() -> cost.CostModel:
    """The configured cost card, with every configured extra-card file."""
    stats = statistics()
    return cost.resolve(stats.cost_model, [pathlib.Path(path) for path in stats.cost_model_paths])


def min_interval_samples() -> int:
    """Fewest samples an interval may be drawn from."""
    return statistics().min_interval_samples


def min_repetitions() -> int:
    """Fewest runs a designed repeat must hold before its intervals are reported."""
    return statistics().min_repetitions


def iclr_text_width() -> float:
    """The ICLR text width, in inches, from ``plotting.widths``."""
    return plotting().widths.iclr_text_in


def iclr_wrap_width() -> float:
    """The body width of an ICLR wrapfigure, in inches, from ``plotting.widths``."""
    return plotting().widths.iclr_wrap_in


def print_body_height() -> float:
    """The body height of a print-size figure with its axis chrome, in inches."""
    return plotting().widths.print_body_height_in


def placed_rtol() -> float:
    """Allowed drift between a saved figure's width and its placed width."""
    return plotting().widths.placed_rtol


def figure_title_pt() -> float:
    """The size of a whole-figure title, in points."""
    return plotting().type.figure_title_pt


def min_figure_title_pt() -> float:
    """The floor a whole-figure title shrinks to, in points."""
    return plotting().type.min_figure_title_pt
