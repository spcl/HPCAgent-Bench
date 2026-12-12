# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A plugin packet's prompt overlays (``overlays = ["<plugin>:<path>"]``) shape the prompts of the setups that run it:
the task prompt's sections are turned off or replaced, an inserted text follows the intro of both prompts, and the
user's own overlays still win. The agent prompt takes it through the ``prompt.md`` the launcher stages."""

import pathlib
from collections.abc import Iterator

import pytest
from hpcagent_agent import plugins as agent_plugins
from hpcagent_agent import prompt_blocks
from hpcagent_agent.driver import driver_env

from hpcagent_bench import config, plugins, prompt_build
from hpcagent_bench import study_tags as tags
from hpcagent_bench.categories import Language, SourceMode
from hpcagent_bench.harness import prompt_config
from hpcagent_bench.harness.prompts import build_prompt
from hpcagent_bench.harness.task import Task
from hpcagent_bench.vocabulary import PACKETS
from tests.fresh_module import fresh
from tests.problem_facts import rendered

TASK = Task("gemm", SourceMode.RESTRICTED, Language.C)

#: The texts every probe plugin ships under ``prompt/``.
TEXTS = {
    "timing.md": "## Timing\nThe plugin times {{ kernel }} itself.\n",
    "timing_two.md": "## Timing\nThe second plugin times {{ kernel }}.\n",
    "about.md": "## Probe\nThe plugin also counts the kernel's calls.\n",
    "keep.md": "## Keep going\nApply one more move.\n",
}


def registered_plugin(root: pathlib.Path, name: str, overlay: str) -> pathlib.Path:
    """Register a plugin whose packet ``name`` applies ``overlay`` (``prompt/overlay.yaml``, ``{name}`` filled) and
    ships :data:`TEXTS` under ``prompt/``."""
    folder = root / name
    (folder / "prompt").mkdir(parents=True)
    for file, text in TEXTS.items():
        (folder / "prompt" / file).write_text(text, encoding="utf-8")
    (folder / "prompt" / "overlay.yaml").write_text(overlay.replace("{name}", name), encoding="utf-8")
    (folder / "plugin.toml").write_text(
        f'name = "{name}"\n\n[packets.{name}]\nname = "{name}"\noverlays = ["{name}:prompt/overlay.yaml"]\n',
        encoding="utf-8",
    )
    plugins.register_packets(agent_plugins.find([folder]))
    tags.registry.cache_clear()
    # Each test registers its own table under the same reference, which keys the task prompt's cache.
    prompt_config.task_blocks.cache_clear()
    return folder


#: A packet that replaces the task prompt's timing and drops its scoring.
TIMING_OFF_SCORING = 'task:\n  set:\n    timing: {text: "file:timing.md"}\n    scoring: {enabled: false}\n'
#: A packet that says what it does after the intro of both prompts.
ABOUT = "".join(
    f'{half}:\n  insert:\n    - {{after: intro, block: {{id: "{{name}}", text: "file:about.md"}}}}\n'
    for half in ("agent", "task")
)


@pytest.fixture
def plugin_root(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[pathlib.Path]:
    """A folder for user plugins registered into the packet vocabulary, which is left as it was found."""
    tags.registry()  # the shipped and installed plugins register first, once
    monkeypatch.setenv(agent_plugins.USER_PLUGIN_DIRS_ENV, str(tmp_path))
    entries, orders = dict(PACKETS.entries), dict(PACKETS.orders)
    yield tmp_path
    PACKETS.entries.clear()
    PACKETS.entries.update(entries)
    PACKETS.orders.clear()
    PACKETS.orders.update(orders)
    tags.registry.cache_clear()


def test_a_packet_replaces_and_turns_off_sections_only_in_its_own_setups(plugin_root: pathlib.Path) -> None:
    registered_plugin(plugin_root, "promptprobe", TIMING_OFF_SCORING)
    without = build_prompt(TASK)

    with config.overridden("record.packet", "promptprobe"):
        sut = build_prompt(TASK)

    assert "The plugin times gemm itself." in sut
    assert "## Scoring" not in sut
    assert "The plugin times gemm itself." not in without
    assert "## Scoring" in without


def test_the_users_own_overlays_win_over_the_packet(plugin_root: pathlib.Path, tmp_path: pathlib.Path) -> None:
    registered_plugin(plugin_root, "promptprobe", TIMING_OFF_SCORING)
    mine = tmp_path / "mine.yaml"
    mine.write_text("task:\n  set:\n    scoring: {enabled: true}\n", encoding="utf-8")

    with config.overridden("prompt.overlays", (str(mine),)), config.overridden("record.packet", "promptprobe"):
        sut = build_prompt(TASK)

    assert "## Scoring" in sut
    assert "The plugin times gemm itself." in sut


def test_two_packets_apply_their_overlays_in_spec_order(plugin_root: pathlib.Path) -> None:
    registered_plugin(plugin_root, "promptone", 'task:\n  set:\n    timing: {text: "file:timing.md"}\n')
    registered_plugin(plugin_root, "prompttwo", 'task:\n  set:\n    timing: {text: "file:timing_two.md"}\n')

    with config.overridden("record.packet", "promptone+prompttwo"):
        sut = build_prompt(TASK)

    assert "The second plugin times gemm." in sut
    assert "The plugin times gemm itself." not in sut


def test_a_packets_about_text_follows_the_intro_only_in_its_own_setups(plugin_root: pathlib.Path) -> None:
    registered_plugin(plugin_root, "promptprobe", ABOUT)
    without = build_prompt(TASK)

    with config.overridden("record.packet", "promptprobe"):
        sut = build_prompt(TASK)

    assert sut.index("The plugin also counts the kernel's calls.") < sut.index("## Timing")
    assert "The plugin also counts" not in without


def test_a_packet_reshapes_the_cluster_prompt_of_its_setups(
    plugin_root: pathlib.Path, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registered_plugin(
        plugin_root,
        "promptprobe",
        'agent:\n  set:\n    build: {enabled: false}\n    keep_improving: {text: "file:keep.md"}\n'
        '  insert:\n    - {after: intro, block: {id: promptprobe, text: "file:about.md"}}\n',
    )
    material = tmp_path / "material"
    material.mkdir()
    (material / "prompt.md").write_text(
        prompt_blocks.resolved(prompt_build.resolve_layers([], "promptprobe")), encoding="utf-8"
    )
    driver = fresh("agent_driver")
    monkeypatch.setenv(driver_env.MATERIAL_DIR_ENV, str(material))

    sut = rendered(driver, "gemm")

    assert "The `compiler` field" not in sut
    assert "## Keep going\nApply one more move." in sut
    assert "Parallelize first" not in sut
    assert sut.index("The plugin also counts the kernel's calls.") < sut.index("## End to end")


def test_the_cluster_prompt_without_a_packet_keeps_every_section_and_no_section_line() -> None:
    sut = rendered(fresh("agent_driver"), "gemm")

    assert "@@section" not in sut
    assert "The `compiler` field" in sut
    assert "Parallelize first" in sut


def test_a_block_no_prompt_has_is_refused(plugin_root: pathlib.Path) -> None:
    registered_plugin(plugin_root, "promptprobe", "task:\n  set:\n    nosuch: {enabled: false}\n")

    with config.overridden("record.packet", "promptprobe"), pytest.raises(ValueError, match="nosuch"):
        build_prompt(TASK)


def test_the_users_own_inserted_text_follows_the_packets(plugin_root: pathlib.Path, tmp_path: pathlib.Path) -> None:
    registered_plugin(plugin_root, "promptprobe", ABOUT)
    mine = tmp_path / "mine.yaml"
    mine.write_text(
        'task:\n  insert:\n    - {after: promptprobe, block: {id: own, text: "The user reads {{ kernel }}\'s log.\\n\\n"}}\n',
        encoding="utf-8",
    )

    with config.overridden("prompt.overlays", (str(mine),)), config.overridden("record.packet", "promptprobe"):
        sut = build_prompt(TASK)

    assert sut.index("The plugin also counts the kernel's calls.") < sut.index("The user reads gemm's log.")


def test_a_plugin_packets_skill_page_is_indexed_in_the_task_prompt(
    plugin_root: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plugin ships its page in its own folder, which is on no template root; the task prompt still finds it."""
    monkeypatch.setenv("HPCAGENT_BENCH_USER_PLUGIN_DIRS", str(plugin_root / "promptprobe"))
    page = plugin_root / "promptprobe" / "skills" / "promptprobe" / "SKILL.md"
    page.parent.mkdir(parents=True)
    page.write_text(
        "---\nname: promptprobe\ndescription: Probe page of the plugin.\nwhen: you drive the probe.\n---\n\nBody.\n",
        encoding="utf-8",
    )
    registered_plugin(plugin_root, "promptprobe", ABOUT)

    with config.overridden("record.packet", "promptprobe"):
        sut = build_prompt(TASK)

    assert "promptprobe" in sut
    assert "you drive the probe" in sut


#: The blocks every arm reads alike: how to keep improving and when to stop.
SHARED_BLOCKS = ("keep_improving", "stop_policy")


@pytest.mark.parametrize("packet", sorted(key for key in PACKETS if key.startswith("cpf")))
def test_a_cpf_packet_keeps_the_stop_rule_of_the_plain_prompt(packet: str) -> None:
    """Under the ``cpf-paper`` variant the stop rule is the same text with and without a CPF packet: the arms of an
    A/A study differ in the source they start from, never in when they are told to stop. Without the variant both
    arms keep the stop policy of ``prompt.md``."""
    variant = [prompt_blocks.CPF_PAPER]
    plain = prompt_build.resolve_layers([], "", user=variant)
    cpf = prompt_build.resolve_layers([], packet, user=variant)

    for block in SHARED_BLOCKS:
        assert block_text(cpf, block) == block_text(plain, block), block
    stop = block_text(plain, "stop_policy")
    assert "You do not have to use your whole budget." in stop
    assert "`within_noise_of_best`" in stop
    assert "give up" not in prompt_blocks.render(cpf).lower()
    default = prompt_blocks.parse((prompt_build.AGENT / "prompt.md").read_text(encoding="utf-8"))
    assert block_text(prompt_build.resolve_layers([], packet), "stop_policy") == block_text(default, "stop_policy")


def block_text(prompt: prompt_blocks.Prompt, block: str) -> str:
    """The rendered text of ``prompt``'s block ``block``."""
    found = [one for one in prompt.blocks if one.id == block and one.enabled]
    assert len(found) == 1, block
    return prompt_blocks.render(prompt_blocks.Prompt(blocks=(found[0],)))
