# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Paper figures embed Liberation Sans for text and mathtext and Liberation Mono for code, and no other font.

Reproducer: style.apply() set no font family, so every bench figure embedded matplotlib's DejaVu Sans.
"""

import pathlib
import re

import matplotlib as mpl

mpl.use("Agg")  # before any pyplot import -- a headless test must never touch a display
import matplotlib.pyplot as plt

from hpcagent_bench.stats import style


def test_a_figure_with_text_math_and_code_embeds_only_liberation_fonts(tmp_path: pathlib.Path) -> None:
    style.apply()
    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    ax.set_xlabel("Speedup over $T_{\\mathrm{ref}}$ ($\\times$)")
    ax.set_ylabel(r"$\mathbf{Tokens}$ $\mathit{per}$ $\mathtt{run}$")
    ax.set_title("Kernel scan_affine_decay")
    ax.text(0.5, 0.5, "kmp", family="monospace")
    out = tmp_path / "fonts.pdf"
    fig.savefig(out)
    plt.close(fig)

    fonts = set(re.findall(rb"/BaseFont /(?:[A-Z]{6}\+)?([A-Za-z-]+)", out.read_bytes()))

    assert fonts == {b"LiberationSans", b"LiberationSans-Italic", b"LiberationSans-Bold", b"LiberationMono"}
