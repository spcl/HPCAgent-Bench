# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``hpcagent-bench plot <figure>`` and its Python API are one thing: each command's ``Options`` holds exactly its
parser's surviving data/selection/output flags at the parser's defaults, and its parser refuses a single-valued flag
given twice. The look and the resampling belong to ``plotting``/``statistics`` config, never to a flag."""

import dataclasses
import importlib
import inspect
import pathlib
import types

import pytest

from hpcagent_bench.stats import plot

#: The positional arguments each figure's command line cannot go without.
REQUIRED: dict[plot.Figure, list[str]] = {
    plot.Figure.EFFICACY: [],
    plot.Figure.KERNEL_SPEEDUPS: [],
    plot.Figure.KERNEL_RUNS: ["obs.db", "--out", "runs.pdf"],
    plot.Figure.SCALING: ["obs.db"],
}

#: HOW flags config owns: one global ``plotting``/``statistics`` section replaces every one of them. Scaling's
#: ``--mode`` is a data-selection flag (which scaling law the small multiples draw), not a look, so it survives.
CONFIG_FLAGS: tuple[str, ...] = (
    "--mark",
    "--mode",
    "--style",
    "--row-width",
    "--dots-row-height",
    "--width",
    "--print-width",
    "--seed",
    "--splits",
    "--cost-model",
    "--cost-models",
)


def command(figure: plot.Figure) -> types.ModuleType:
    return importlib.import_module(plot.command(figure))


@pytest.mark.parametrize("figure", list(plot.Figure))
def test_options_are_the_flags_at_their_defaults(figure: plot.Figure, capsys: pytest.CaptureFixture[str]) -> None:
    module = command(figure)
    parsed = vars(module.build_parser().parse_args(REQUIRED[figure]))
    filled = dataclasses.asdict(module.build_parser().parse_args(REQUIRED[figure], namespace=module.Options()))
    assert filled == parsed
    given = {name for name in ("observations", "out") if parsed[name] != dataclasses.asdict(module.Options())[name]}
    assert dataclasses.asdict(module.Options()) == {
        name: None if name in given else value for name, value in parsed.items()
    }
    # A single-valued flag given twice is refused.
    parser = module.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([*REQUIRED[figure], "--experiment", "a", "--experiment=b"])
    assert "--experiment given 2 times" in capsys.readouterr().err
    assert parser.prog == f"hpcagent-bench plot {figure.text}"


@pytest.mark.parametrize("figure", list(plot.Figure))
def test_a_plot_parser_has_no_config_owned_flag(figure: plot.Figure, capsys: pytest.CaptureFixture[str]) -> None:
    """A look, a resampling seed or a cost card is resolved from config at plot() entry, never from the CLI."""
    parser = command(figure).build_parser()
    options = set(parser._option_string_actions)  # pyright: ignore[reportPrivateUsage] -- argparse has no public list
    allowed = {"--mode"} if figure is plot.Figure.SCALING else set()
    assert not (set(CONFIG_FLAGS) - allowed) & options
    for flag in set(CONFIG_FLAGS) - allowed:
        with pytest.raises(SystemExit):
            parser.parse_args([*REQUIRED[figure], f"{flag}=x"])
        assert f"unrecognized arguments: {flag}=x" in capsys.readouterr().err


@pytest.mark.parametrize("figure", list(plot.Figure))
def test_plot_returns_actual_pdf_paths(figure: plot.Figure) -> None:
    signature = inspect.signature(command(figure).plot)
    assert list(signature.parameters) == ["options"]
    assert signature.return_annotation == tuple[pathlib.Path, ...]


def test_efficacy_refuses_a_flag_its_route_never_reads() -> None:
    efficacy = command(plot.Figure.EFFICACY)
    with pytest.raises(SystemExit, match=r"--experiment, --include-incomplete: not read on the --pairs-csv route"):
        efficacy.main(["obs.csv", "--pairs-csv", "pairs.csv", "--experiment", "llr40", "--include-incomplete"])
    with pytest.raises(SystemExit, match=r"--treatment: not read on the --comparison route"):
        efficacy.main(["obs.csv", "--comparison", "treatment=lang-skills", "--treatment", "lang-skills"])
    with pytest.raises(SystemExit, match=r"--intervention: not read on the --experiment route"):
        efficacy.main(["obs.csv", "--experiment", "llr40", "--intervention", "lang-skills"])
