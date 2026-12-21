# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The one save idiom every figure goes through."""

import pathlib
import re

import matplotlib as mpl
import pytest

mpl.use("Agg")

import matplotlib.pyplot as plt

from hpcagent_bench import config
from hpcagent_bench.stats import style, theme


def test_save_reads_formats_dpi_and_preview_dir_at_call_time(tmp_path: pathlib.Path) -> None:
    """``plotting.output`` is the one home of the output contract: no caller needs to pass formats or dpi."""
    fig, ax = plt.subplots(figsize=(2.0, 1.0))
    ax.plot([1.0, 2.0])
    with (
        config.overridden("plotting.output.formats", ["svg"]),
        config.overridden("plotting.output.dpi", 100.0),
        config.overridden("plotting.output.preview_dir", str(tmp_path / "preview")),
    ):
        style.save(fig, tmp_path / "figure")
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == ["figure.svg"]
    assert (tmp_path / "preview" / "figure.png").is_file()


def test_a_figure_is_written_in_exactly_the_formats_asked_for(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stale file in a format nobody asked for is read as current by whoever opens the directory."""
    fig, _ = plt.subplots()
    stem = style.save(fig, tmp_path / "nested" / "figure", formats=("pdf", "svg"))
    assert sorted(p.name for p in stem.parent.iterdir()) == ["figure.pdf", "figure.svg"]
    # A published figure is regenerated and diffed against the committed one. A file that stamps the time of its write
    # differs on every rerun, so a changed number cannot be told from a rerun.
    for epoch, folder in (("0", "first"), ("86400", "second")):
        monkeypatch.setenv("SOURCE_DATE_EPOCH", epoch)
        fig, axes = plt.subplots()
        axes.plot([1.0, 2.0, 3.0])
        style.save(fig, tmp_path / folder / "figure", formats=("pdf", "svg", "png"))
    for name in ("figure.pdf", "figure.svg", "figure.png"):
        first, second = (tmp_path / folder / name for folder in ("first", "second"))
        assert first.read_bytes() == second.read_bytes(), f"{name} depends on when it was saved"


@pytest.mark.parametrize(("scale", "minor_grid"), [
    ("linear", False),
    ("log", True),
])  # fmt: skip
def test_the_value_axis_helper_rules_minors_on_a_log_axis_only(scale: str, minor_grid: bool) -> None:
    """One helper, one grid. Every figure goes through ``value_axis``, so the minor ruling it draws on a log axis is
    what every log value axis gets; a linear axis does not know whether it holds log2 units or a count."""
    fig, ax = plt.subplots()
    ax.set_yscale(scale)
    style.value_axis(ax, "y")
    assert any(line.get_visible() for line in ax.yaxis.get_gridlines())
    drawn = [tick for tick in ax.yaxis.get_minor_ticks() if tick.gridline.get_visible()]
    assert bool(drawn) == minor_grid
    assert not [tick for tick in ax.xaxis.get_major_ticks() if tick.gridline.get_visible()]


def test_a_log_value_axis_labels_no_minor_tick_in_scientific_notation() -> None:
    """Matplotlib's own log minor formatter labels a 3x10^n tick whenever few majors are visible, which puts a
    scientific-notation number on an axis whose majors are plain ones."""
    fig, ax = plt.subplots()
    ax.set_yscale("log")
    ax.set_ylim(400.0, 3000.0)
    style.value_axis(ax, "y", log_base=10.0)
    fig.canvas.draw()
    texts = [tick.get_text() for tick in ax.yaxis.get_minorticklabels()]
    assert texts
    assert not any(texts)


def test_a_point_mark_that_never_delivered_an_answer_carries_a_cross_on_the_model_shape() -> None:
    """A kernel the setup was served and never solved enters every aggregate at 1x and keeps its tokens, so the mark
    is a PLACEHOLDER, not a measurement."""
    fig, ax = plt.subplots()
    style.point_mark(ax, 0.0, 1.0, "#0072b2", "o", True, delivered=True)
    delivered_marks = len(ax.collections)
    style.point_mark(ax, 1.0, 1.0, "#0072b2", "o", True, delivered=False)
    assert len(ax.collections) == delivered_marks * 2 + 1
    assert ax.collections[-1].get_zorder() > style.MARK_Z


def small_figure(width_in: float, fontsize: float | None = None) -> plt.Figure:
    """A one-axes figure at ``width_in`` whose text is all ``fontsize`` and whose ink is narrower."""
    fontsize = theme.tier("print").tick_pt if fontsize is None else fontsize
    fig, ax = plt.subplots(figsize=(width_in, 1.5))
    ax.plot([1.0, 2.0])
    ax.tick_params(labelsize=fontsize)
    ax.set_xlabel("x", fontsize=fontsize)
    fig.tight_layout(pad=1.5)
    return fig


def test_a_paper_figure_is_saved_exactly_as_wide_as_it_is_placed(tmp_path: pathlib.Path) -> None:
    """A tight crop sets the width from the ink, and the page then rescales the type by placed/drawn: the cost figure
    was drawn 2.586in wide, placed at 2.475in, and printed its 7pt ticks at 6.7pt."""
    style.save(
        small_figure(theme.iclr_wrap_width()), tmp_path / "wrap", formats=("pdf",), width_in=theme.iclr_wrap_width()
    )

    box = re.search(rb"/MediaBox\s*\[\s*0 0 ([0-9.]+)", (tmp_path / "wrap.pdf").read_bytes())
    assert box is not None
    assert float(box.group(1)) / 72.0 == pytest.approx(theme.iclr_wrap_width(), abs=1e-3)


@pytest.mark.parametrize("fontsize", [theme.tier("print").min_pt - 1.0, theme.tier("print").title_pt + 2.0])
def test_a_paper_figure_with_type_off_the_print_scale_is_refused(tmp_path: pathlib.Path, fontsize: float) -> None:
    """Text that one figure shrinks to fit (or draws at authoring size) prints at a size no other figure on the page
    uses; the save refuses it instead of writing it."""
    with pytest.raises(ValueError, match="text outside"):
        style.save(small_figure(3.0, fontsize), tmp_path / "f", formats=("pdf",), width_in=3.0)


def test_a_paper_figure_drawn_at_another_width_is_refused(tmp_path: pathlib.Path) -> None:
    """A canvas of the wrong width would be rescaled by the page, which is the defect the check exists for."""
    with pytest.raises(ValueError, match="placed at"):
        style.save(small_figure(3.0), tmp_path / "f", formats=("pdf",), width_in=theme.iclr_wrap_width())


def test_a_self_sized_figure_on_the_print_scale_still_has_its_type_checked(tmp_path: pathlib.Path) -> None:
    """``fixed`` figures (efficacy, per-kernel) size their own canvas; ``print_size`` gives them the same check."""
    with pytest.raises(ValueError, match="text outside"):
        style.save(small_figure(3.0, 12.0), tmp_path / "f", formats=("pdf",), fixed=True, print_size=True)


def test_print_type_scale_reads_plotting_config_at_call_time() -> None:
    """Every figure size comes from ``plotting.type``: a changed tier size reaches the next scale built."""
    # Reproducer: type sizes were module constants (PRINT_SCALE, PRINT_TICK_PT) and ignored plotting.type.print.tick_pt.
    # The tier must stay ordered (tick <= label <= title), so the larger tick drags the two above it along.
    with (
        config.overridden("plotting.type.print.tick_pt", 9.0),
        config.overridden("plotting.type.print.label_pt", 9.5),
        config.overridden("plotting.type.print.title_pt", 10.0),
    ):
        assert style.type_scale("print").tick_pt == 9.0
        assert style.type_scale("print").annotation_pt == 9.0
    assert style.type_scale("print").tick_pt == theme.tier("print").tick_pt
