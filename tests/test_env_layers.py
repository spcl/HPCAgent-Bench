# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Base envs render flat from protocol.yaml and the site experiments.yaml, and each submission gets its own snapshot."""

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

import pydantic
import pytest
import yaml
from hpcagent_agent import yaml_file

from hpcagent_bench import config, paths
from hpcagent_bench.harness.task import Language
from tests.env_render import BASES, env_spec, rendered

REPO = paths.ROOT
CLUSTER = REPO / "hpcagent_bench" / "cluster"
EXPERIMENTS = paths.EXPERIMENTS_DIR
LAYERS = CLUSTER / "env_layers.sh"
KEY = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")


def site_of(text: str) -> env_spec.Site:
    """A site file's text as the model validates it (the names it uses are :func:`env_spec.check_site`'s)."""
    return env_spec.Site.model_validate(yaml.safe_load(text))


def spec_of(**experiments: dict[str, object]) -> dict[str, env_spec.Experiment]:
    """The experiments ``name=fields``, validated as an ``experiments.yaml`` would."""
    return {name: env_spec.Experiment.model_validate(fields) for name, fields in experiments.items()}


def bash() -> str:
    path = shutil.which("bash")
    assert path is not None
    return path


def layers(*args: str, cwd: pathlib.Path = EXPERIMENTS) -> str:
    """Run env_layers.sh with ``args`` in ``cwd``; its stdout."""
    env = {**os.environ, "HPCAGENT_BENCH_HOST_PYTHON": sys.executable}
    return subprocess.run(
        [bash(), str(LAYERS), *args], cwd=cwd, env=env, capture_output=True, text=True, check=True
    ).stdout


def flat(text: str) -> dict[str, str]:
    """KEY -> VALUE of every assignment line, refusing a key assigned twice."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        match = KEY.match(line)
        if match:
            assert match[1] not in out, f"{match[1]} assigned twice"
            out[match[1]] = match[2]
    return out


def test_an_env_file_renders_as_written(tmp_path: pathlib.Path) -> None:
    (tmp_path / "my.env").write_text("# note\nA=1\nB=${SCRATCH:?}/x\nA=2\nD=\n")
    assert layers("render", "my.env", cwd=tmp_path).splitlines() == ["A=2", "B=${SCRATCH:?}/x", "D="]


def test_a_model_layer_chain_lists_each_parent_once_before_its_child() -> None:
    """qwen38 extends replicas and sglang, both of which extend served: served comes once, first."""
    chain = env_spec.layer_chain(env_spec.SITE.model["qwen38"], "model.qwen38")
    assert [where for where, _ in chain] == ["layer.served", "layer.replicas", "layer.sglang", "model.qwen38"]


def test_a_missing_parent_fails_loudly() -> None:
    with pytest.raises(SystemExit, match="extends unknown layer gone"):
        env_spec.layer_chain(env_spec.Layer(extends=("gone",), config={"agent.workers": 1}), "model.x")


def test_an_unknown_model_or_experiment_fails_loudly() -> None:
    for target, message in (
        ("experiment:nosuchmodel", "no model.nosuchmodel"),
        ("nosuchexperiment:qwen38", "no experiment nosuchexperiment"),
        ("base-qwen38", "neither <experiment>:<model>, an experiment nor an env file"),
    ):
        run = subprocess.run(
            [sys.executable, str(CLUSTER / "env_spec.py"), "render", target],
            capture_output=True,
            text=True,
            check=False,
        )
        assert run.returncode != 0, target
        assert message in run.stderr, run.stderr


def test_the_shell_and_the_module_render_a_base_identically() -> None:
    """render_env (what the submitters call) and env_spec.render agree. render_env runs ``env_spec render`` itself,
    so one base checks the wiring; every base's content is checked against the module below."""
    name = BASES[0]
    assert layers("render", name) == rendered(name), name


@pytest.mark.parametrize("name", BASES)
def test_every_base_renders_to_a_complete_flat_env_naming_a_known_language(name: str) -> None:
    """Each base carries every launcher placeholder, assigns no key twice and names a known language."""
    values = flat(rendered(name))
    for key in ("SETUP", "RUN_ROOT", "PROBLEMS_FILE", "AMD_CE_ENV", "LANGUAGE", "AGENT_MAX_TOKENS"):
        assert key in values, f"{name} renders no {key}"
    assert Language.parse(values["LANGUAGE"])


def test_every_model_layer_is_listed_in_every_experiment() -> None:
    """Adding a model is adding its layer: it renders in every experiment with no experiments.yaml edit."""
    models = sorted(env_spec.SITE.model)
    spec = env_spec.load_spec()
    assert sorted(BASES) == sorted(f"{experiment}:{model}" for experiment in spec for model in models)


def test_a_fortran_base_extends_its_c_base_and_keeps_every_key() -> None:
    """llrbase-fortran extends llrbase-c: it may override keys but never lose one."""
    assert env_spec.load_spec()["llrbase-fortran"].extends == "llrbase-c"
    for model in (member.value for member in env_spec.Model):
        c_values, fortran_values = flat(rendered(f"llrbase-c:{model}")), flat(rendered(f"llrbase-fortran:{model}"))
        assert set(c_values) <= set(fortran_values)
        assert fortran_values["LANGUAGE"] == "fortran"


def test_a_model_layer_wins_over_the_experiment_and_a_models_entry_over_both() -> None:
    """qwen38pp's layer (via layer.pp) beats an experiment's env; a models entry beats the layer, and a child
    experiment's models entry beats its parent's."""
    mla = {"inference.engine_env": {"SGLANG_ROCM_FUSED_DECODE_MLA": "7"}}
    spec = spec_of(
        t={"config": mla},
        u={"config": mla, "models": {"qwen38pp": {"inference.nodes": 9}}},
        v={"extends": "u", "models": {"qwen38pp": {"inference.nodes": 5}}},
    )
    assert env_spec.render("t:qwen38pp", spec)["SGLANG_ROCM_FUSED_DECODE_MLA"] == "0"
    assert env_spec.render("t:qwen38", spec)["SGLANG_ROCM_FUSED_DECODE_MLA"] == "7"
    assert env_spec.render("u:qwen38pp", spec)["INFERENCE_NODES"] == "9"
    assert env_spec.render("v:qwen38pp", spec)["INFERENCE_NODES"] == "5"


BUDGET_KEYS = ("AGENT_TIMEOUT_SECONDS", "AGENT_MAX_TOKENS", "AGENT_MAX_OUTPUT_TOKENS")
#: The same budget as config keys.
BUDGET_CONFIG = ("agent.timeout_s", "agent.max_tokens", "agent.max_output_tokens")


@pytest.mark.parametrize("experiment", sorted(env_spec.load_spec()))
def test_an_experiments_budget_is_the_same_for_every_model(experiment: str) -> None:
    """A track budget binds every model alike: the bare experiment render (what a submitter reads) equals every
    experiment:model render on both budget keys."""
    track = env_spec.render(experiment)
    assert all(track.get(key, "").isdigit() for key in BUDGET_KEYS), track
    for model in (member.value for member in env_spec.Model):
        values = env_spec.render(f"{experiment}:{model}")
        assert {key: values[key] for key in BUDGET_KEYS} == {key: track[key] for key in BUDGET_KEYS}, model


#: The token limits: one for every experiment, model and hardware, defaulted in config.yaml only.
TOKEN_KEYS = ("agent.max_tokens", "agent.max_output_tokens")


def test_no_model_layer_or_models_entry_sets_a_budget() -> None:
    """The wall clock lives on the experiment only, the token limits default in config.yaml only: a model-level budget
    would split a track by model."""
    assert all(isinstance(config.default_value(key), int) for key in TOKEN_KEYS)
    assert not set(env_spec.PROTOCOL.tuner.config) & set(BUDGET_CONFIG), "tuner"
    for name, preset in env_spec.PROTOCOL.requests.items():
        assert not set(preset.config) & set(BUDGET_CONFIG), f"requests.{name}"
    for name, layer in env_spec.LAYERS.items():
        assert not set(layer.config) & set(BUDGET_CONFIG), f"layer.{name}"
    for name, model in env_spec.SITE.model.items():
        assert not set(model.config) & set(BUDGET_CONFIG), f"model.{name}"
    for name, hardware in env_spec.SITE.hardware.items():
        entries = [(name, hardware.config), *((f"{name}.models.{m}", e) for m, e in hardware.models.items())]
        for where, entry in entries:
            assert not set(entry) & set(BUDGET_CONFIG), f"hardware.{where}"
    spec = env_spec.load_spec()
    overriding = {name for name, experiment in spec.items() if set(experiment.config) & set(TOKEN_KEYS)}
    assert overriding == {"fxlong"}, "experiments that override a token limit"
    for name, experiment in spec.items():
        for model, entry in experiment.models.items():
            assert not set(entry) & set(BUDGET_CONFIG), f"{name}.models.{model}"


def test_an_experiment_that_overrides_a_token_limit_is_recorded_so() -> None:
    """docs/matched_limits.md, "One way to set a limit": the record names where the limits came from."""
    spec = spec_of(
        t={"config": {"agent.timeout_s": 100}},
        u={"config": {"agent.timeout_s": 100, "agent.max_tokens": 1}},
    )
    common, override = env_spec.render("t:qwen38", spec), env_spec.render("u:qwen38", spec)
    assert (common[env_spec.LIMITS_SOURCE_ENV], override[env_spec.LIMITS_SOURCE_ENV]) == ("common", "experiment")
    assert env_spec.config_of("u:qwen38", spec)[env_spec.LIMITS_SOURCE_KEY] == "experiment"


def test_an_experiment_cannot_stamp_the_limits_source_itself() -> None:
    """The render derives it from the limits, so a table that sets it would record a source the limits do not show."""
    spec = spec_of(t={"config": {"record.limits_source": "common"}})
    with pytest.raises(SystemExit, match="stamped by the render"):
        env_spec.render("t:qwen38", spec)


@pytest.mark.parametrize("key", sorted(env_spec.LIMIT_OVERRIDE_KEYS))
def test_no_table_may_change_an_episodes_limits_after_its_experiment_set_them(key: str) -> None:
    """Limits are fixed per experiment: a rerun under scaled limits is no setting, in any table of a site file."""
    for table in (f"experiment: {{t: {{config: {{{key}: 2x}}}}}}", f"site: {{{key}: 2x}}"):
        with pytest.raises(pydantic.ValidationError, match="limits are fixed per experiment"):
            site_of(table)


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"agent.crash_relaunch": "retry"}, "'resume' or 'fresh'"),
        ({"agent.crash_attempts": "x"}, "valid integer"),
        ({"agent.crash_attempts": 5}, "less than or equal to 4"),
        ({"agent.crash_attempts": 0}, "greater than or equal to 1"),
        ({"agent.claude.max_output_tokens": "32k"}, "valid integer"),
        ({"agent.auto_submit": "always"}, "'best_scored' or 'off'"),
    ],
)
def test_a_run_protocol_value_is_checked_when_the_file_loads(entry: dict[str, object], message: str) -> None:
    """A wrong type or a value out of range fails naming the key, before any render."""
    key = next(iter(entry))
    with pytest.raises(pydantic.ValidationError, match=rf"{re.escape(key)}: .*{message}"):
        spec_of(t={"config": {"agent.timeout_s": 100, **entry}})


def test_a_models_entry_never_sets_a_run_protocol_key() -> None:
    with pytest.raises(SystemExit, match=r"sets agent.max_tokens: only experiment.<name>.config"):
        env_spec.load_spec(site_of("experiment: {a: {models: {qwen38: {agent.max_tokens: 1}}}}"))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("agent.crash_relaunch", "fresh"),
        ("agent.crash_attempts", 1),
        ("agent.claude.max_output_tokens", 1000),
        ("agent.auto_submit", "off"),
    ],
)
def test_a_hardware_or_model_table_never_sets_a_run_protocol_key(
    monkeypatch: pytest.MonkeyPatch, key: str, value: object
) -> None:
    """The defaults are config.yaml's and only experiment.<name>.config overrides them: a hardware.*, hardware.*.models.*
    or models.* entry naming one is refused where it is read."""
    text = json.dumps(value)
    hardware = site_of(f"hardware: {{h: {{config: {{{key}: {text}}}}}, s: {{models: {{qwen38: {{{key}: {text}}}}}}}}}")
    monkeypatch.setattr(env_spec, "SITE", hardware)
    with pytest.raises(SystemExit, match=rf"hardware\.h sets {re.escape(key)}"):
        env_spec.hardware_env("h", None)
    with pytest.raises(SystemExit, match=rf"hardware\.s\.models\.qwen38 sets {re.escape(key)}"):
        env_spec.hardware_env("s", "qwen38")
    with pytest.raises(SystemExit, match=rf"models\.qwen38 sets {re.escape(key)}"):
        env_spec.table_config({key: value}, "models.qwen38")


@pytest.mark.parametrize(
    ("site", "message"),
    [
        ("common: {X: 1}", r"experiments\.yaml:\n  common: Extra inputs are not permitted"),
        ("requests: {default: {X: 1}}", r"experiments\.yaml:\n  requests: Extra inputs are not permitted"),
        ("layer: {served: {config: {agent.workers: 1}}}", r"layer: redefines the layers \['served'\] of protocol.yaml"),
    ],
    ids=["common", "requests", "bench-layer"],
)
def test_a_site_file_never_redefines_the_bench_protocol(site: str, message: str, tmp_path: pathlib.Path) -> None:
    """A site's experiments.yaml adds site, layers, models, hardware and experiments, never the bench's tables."""
    path = tmp_path / "experiments.yaml"
    path.write_text(site)
    with pytest.raises(yaml_file.YamlFileError, match=message):
        env_spec.check_site(env_spec.PROTOCOL, yaml_file.load(path, env_spec.TypeAdapter(env_spec.Site)))


def test_a_site_key_renders_over_the_defaults_and_a_protocol_key_there_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """site sits between config.yaml and the experiment, and may not set a run-protocol key."""
    monkeypatch.setattr(env_spec, "SITE", env_spec.SITE.model_copy(update={"site": {"judge.port": 9900}}))
    assert env_spec.render("experiment")["JUDGE_PORT"] == "9900"
    monkeypatch.setattr(env_spec, "SITE", env_spec.SITE.model_copy(update={"site": {"agent.max_tokens": 1}}))
    with pytest.raises(SystemExit, match=r"site sets agent.max_tokens"):
        env_spec.render("experiment")


@pytest.mark.parametrize(
    ("text", "field"),
    [
        ("experiment: {experiment: {typo: 1}}", "experiment.experiment.typo"),
        ("experiment: {experiment: {config: {not-a-key: 1}}}", "experiment.experiment.config: .*not-a-key: no such"),
        ("experiment: {experiment: {config: {judge.port: 1.5}}}", "experiment.experiment.config: .*judge.port: "),
        (
            "experiment: {experiment: {config: {inference.mdoe: pp}}}",
            "experiment.experiment.config: .*inference.mdoe: ",
        ),
        (
            "experiment: {experiment: {config: {inference.mode: both}}}",
            "experiment.experiment.config: .*inference.mode: ",
        ),
        ("experiment: {experiment: {env: {INFERENCE_MODE: pp}}}", "experiment.experiment.env"),
        ("experiment: {Experiment_X: {env: {}}}", "experiment.Experiment_X"),
        ("model: {m: {name: Only a name}}", "model.m"),
    ],
    ids=[
        "unknown-field",
        "bad-key",
        "float-value",
        "misspelled-key",
        "bad-value",
        "env-form",
        "bad-name",
        "name-without-checkpoint",
    ],
)
def test_the_spec_refuses_what_it_cannot_render_naming_the_field(text: str, field: str, tmp_path: pathlib.Path) -> None:
    """A config key is a config.yaml leaf and its value the leaf's type; the old `env:` form is no field any more."""
    path = tmp_path / "experiments.yaml"
    path.write_text(text)
    with pytest.raises(yaml_file.YamlFileError, match=rf"experiments\.yaml:\n  {field}"):
        yaml_file.load(path, env_spec.TypeAdapter(env_spec.Site))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("experiment: {a: {extends: gone}}", r"experiment\.a\.extends: no experiment gone"),
        ("experiment: {a: {models: {nosuchmodel: {}}}}", r"experiment\.a\.models: no model \['nosuchmodel'\]"),
        ("experiment: {a: {requests: nosuchpreset}}", r"experiment\.a\.requests: no preset nosuchpreset"),
        ("bench: {b: {model: nosuchmodel}}", r"bench\.b\.model: no model nosuchmodel"),
    ],
)
def test_a_name_the_site_does_not_declare_is_refused_naming_the_field(text: str, message: str) -> None:
    with pytest.raises(yaml_file.YamlFileError, match=message):
        env_spec.check_site(env_spec.PROTOCOL, site_of(text))


def test_a_ladder_and_server_arguments_export_as_the_double_quoted_words_a_job_sources() -> None:
    """The files hold a list and a plain string: the exported lines are the quoted forms the jobs always read."""
    qwen, pipeline = env_spec.render("experiment:qwen38"), env_spec.render("experiment:qwen38pp")
    assert qwen["HPCAGENT_BENCH_AGENT_EFFORT_LADDER"] == "low,medium,xhigh"
    assert pipeline["HPCAGENT_BENCH_AGENT_EFFORT_LADDER"] == "", "no ladder is the empty text"
    assert qwen["SGLANG_EXTRA_ARGS"].startswith('"--chat-template ${HPCAGENT_BENCH_REPO}/containers/')
    assert qwen["SGLANG_EXTRA_ARGS"].endswith('--enable-cache-report"')
    assert (
        env_spec.render("t:qwen38", spec_of(t={"models": {"qwen38": {"inference.model": ""}}}))["VLLM_MODEL"] == ""
    ), "an empty text is assigned empty"


def test_a_model_with_a_display_name_takes_its_figure_slot_in_file_order() -> None:
    """One entry defines a model: its serving setup and, when it has a name and a checkpoint, its slot in figures."""
    from hpcagent_bench.models import register_site_models
    from hpcagent_bench.vocabulary import MODELS

    register_site_models()
    named = [(tag, model.name, model.serves) for tag, model in env_spec.SITE.model.items() if model.name]
    assert [(tag, MODELS[tag].name, MODELS[tag].serves) for tag in MODELS.entries] == named
    assert "oss120bhosted" in env_spec.SITE.model
    assert "oss120bhosted" not in MODELS.entries, "a hosted model without a display name has no slot"


def test_an_env_value_is_written_as_shell_text_once() -> None:
    """A flag, a number, a text with and without whitespace: the exported line reads back as the value."""
    shell = env_spec.shell_text
    assert [shell(value) for value in (True, False, 40, "a b", "plain", "")] == [
        "true",
        "false",
        "40",
        '"a b"',
        "plain",
        "",
    ]
    assert shell('say "hi" now') == '"say \\"hi\\" now"'
    assert shell("--chat-template ${HPCAGENT_BENCH_REPO}/x") == '"--chat-template ${HPCAGENT_BENCH_REPO}/x"'


def test_a_config_value_is_written_as_launch_text_once() -> None:
    """The launcher freezes the transport text into the run file and a script reads the legacy text: a list is comma
    separated, a map is JSON in single quotes, a whole float has no ``.0``, a flag is true or 1."""
    transport, legacy = env_spec.transport_text, env_spec.legacy_text
    assert [transport(value) for value in (None, True, 7200.0, 0.5, ["load", "layout"], [], "a b")] == [
        "",
        "true",
        "7200",
        "0.5",
        "load,layout",
        "",
        '"a b"',
    ]
    assert transport({"A": "1"}) == """'{"A":"1"}'"""
    assert (legacy(True), legacy(False), legacy(None)) == ("1", "0", "")


def test_a_render_stamps_the_config_it_names_and_lands_in_the_run_file(tmp_path: pathlib.Path) -> None:
    """The map a render names reaches a run file's ``config`` as typed values: the launcher evaluates each transport
    line as a sourcing shell does (submit.sh setup_run_file) and freezes the result."""
    from hpcagent_bench import run_file

    lines = tmp_path / "render.env"
    lines.write_text(env_spec.as_text(env_spec.render("experiment:qwen38pp")))
    evaluated = subprocess.run(
        [
            bash(),
            "-c",
            'set +u; while IFS= read -r line; do key="${line%%=*}"; '
            '[[ "${line}" == *=* && "${key}" =~ ^HPCAGENT_BENCH_[A-Z0-9_]+$ ]] || continue; '
            'eval "${line}"; printf "%s=%s\\n" "${key}" "${!key}"; done < "$1"',
            "bash",
            str(lines),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    resolved = tmp_path / "resolved.env"
    resolved.write_text(evaluated)
    values = run_file.resolved_values(resolved)
    named = env_spec.config_of("experiment:qwen38pp")
    assert set(named) <= set(values), sorted(set(named) - set(values))
    for key, value in named.items():
        if not (isinstance(value, str) and "${" in value):
            assert values[key] == value, key
    assert values["inference.engine_env"]["NCCL_NET_GDR_LEVEL"] == "LOC"
    assert values["inference.nodes"] == 4
    assert values["requests.allow"] == []


def test_an_experiment_extending_an_unknown_experiment_fails_loudly() -> None:
    with pytest.raises(yaml_file.YamlFileError, match="no experiment gone"):
        env_spec.check_site(env_spec.PROTOCOL, site_of("experiment: {a: {extends: gone}}"))


def test_an_extends_cycle_fails_loudly() -> None:
    spec = spec_of(a={"extends": "b"}, b={"extends": "a"})
    with pytest.raises(SystemExit, match="cycle"):
        env_spec.render("a:qwen38", spec)


def snapshot(workdir: pathlib.Path, setup: str) -> pathlib.Path:
    """Snapshot workdir/setup.env for ``setup``; the snapshot's path."""
    return workdir / layers("snapshot", "setup.env", setup, cwd=workdir).strip()


def fingerprint(path: pathlib.Path) -> tuple[int, int, bytes]:
    """Inode, mtime and bytes: all three stay put when nothing rewrites the file."""
    stat = path.stat()
    return stat.st_ino, stat.st_mtime_ns, path.read_bytes()


def test_a_snapshot_is_read_only_and_owns_its_problems_copy(tmp_path: pathlib.Path) -> None:
    (tmp_path / "problems-a.jsonl").write_text('{"kernel": "k1"}\n')
    (tmp_path / "setup.env").write_text("SETUP=a\nPROBLEMS_FILE=problems-a.jsonl\n")
    env = snapshot(tmp_path, "a")
    values = flat(env.read_text())
    problems = tmp_path / values["PROBLEMS_FILE"]
    assert env.parent.name == ".rendered"
    assert env.name.startswith("a-")
    assert problems.read_text() == '{"kernel": "k1"}\n'
    assert values["SETUP"] == "a"
    assert not env.stat().st_mode & 0o222
    assert not problems.stat().st_mode & 0o222


def test_a_second_submission_never_touches_the_first_snapshot(tmp_path: pathlib.Path) -> None:
    """Re-staging the setup (new env AND new problems under the same names) leaves snapshot one as it was."""
    (tmp_path / "problems-a.jsonl").write_text('{"kernel": "k1"}\n')
    (tmp_path / "setup.env").write_text("SETUP=a\nAGENT_MAX_TOKENS=1\nPROBLEMS_FILE=problems-a.jsonl\n")
    first = snapshot(tmp_path, "a")
    first_problems = tmp_path / flat(first.read_text())["PROBLEMS_FILE"]
    before = {path: fingerprint(path) for path in (first, first_problems)}

    (tmp_path / "problems-a.jsonl").write_text('{"kernel": "k2"}\n')
    (tmp_path / "setup.env").write_text("SETUP=a\nAGENT_MAX_TOKENS=2\nPROBLEMS_FILE=problems-a.jsonl\n")
    second = snapshot(tmp_path, "a")

    assert second != first
    assert flat(second.read_text())["AGENT_MAX_TOKENS"] == "2"
    assert (tmp_path / flat(second.read_text())["PROBLEMS_FILE"]).read_text() == '{"kernel": "k2"}\n'
    assert {path: fingerprint(path) for path in before} == before


def test_the_job_gets_the_snapshot_not_the_setup_env(tmp_path: pathlib.Path) -> None:
    """submit_setup_job hands sbatch the snapshot as services.sbatch's argument."""
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    # appends: the agent job's sbatch is followed by its chained finalize-grade job's
    (stub_dir / "sbatch").write_text("#!/bin/sh\nprintf '%s\\n' \"$@\" >> sbatch.args\necho 4242\n")
    (stub_dir / "sbatch").chmod(0o755)
    (tmp_path / "problems-a.jsonl").write_text('{"kernel": "k1"}\n')
    (tmp_path / "setup.env").write_text("SETUP=a\nPROBLEMS_FILE=problems-a.jsonl\n")
    probe = tmp_path / "probe.sh"
    probe.write_text(
        f"set -eu\n. {CLUSTER / 'submit_common.sh'}\nsetup_nodes() {{ echo 1; }}\nsubmit_setup_job setup.env a 00:10:00\n"
    )
    env = {
        "PATH": f"{stub_dir}:/usr/bin:/bin",
        "SUBMITTING": "1",
        "SBATCH_ACCOUNT": "project",
        "HPCAGENT_BENCH_JOB_GPUS_PER_NODE": "4",
        "HPCAGENT_BENCH_HOST_PYTHON": sys.executable,
        "HPCAGENT_BENCH_REPO": str(tmp_path),  # outside git: no uncommitted change to refuse
        "HPCAGENT_BENCH_SCRATCH": str(tmp_path / "scratch"),
    }
    subprocess.run([bash(), str(probe)], env=env, cwd=tmp_path, capture_output=True, text=True, check=True)
    args = (tmp_path / "sbatch.args").read_text().splitlines()
    scripts = [index for index, arg in enumerate(args) if arg.endswith("/services.sbatch")]
    assert len(scripts) == 1
    path = pathlib.Path(args[scripts[0] + 1])
    assert path.parent == tmp_path / ".rendered"
    assert flat(path.read_text())["SETUP"] == "a"


#: vLLM-only knobs: the engine-core handshake deadline vllm.envs reads, which sglang.launch_server never does.
VLLM_ONLY_KNOBS = ("inference.engine_ready_timeout_s",)


@pytest.mark.parametrize("model", sorted(env_spec.SITE.model))
def test_a_model_layer_sets_no_knob_its_engine_or_readers_ignore(model: str) -> None:
    """A knob nothing reads implies a deadline that does not exist: a vLLM-only key on an SGLang model, or an
    inference.ready_timeout_s beside the agent.ready_timeout_s every reader takes first (serve-only.sbatch, the agent
    driver)."""
    own = env_spec.SITE.model[model].config
    layered: dict[str, object] = {}
    for where, layer in env_spec.layer_chain(env_spec.SITE.model[model], f"model.{model}"):
        layered = env_spec.merged(layered, env_spec.table_config(layer.config, where))
    if layered.get("inference.engine") == "sglang":
        assert not set(VLLM_ONLY_KNOBS) & own.keys()
    if "agent.ready_timeout_s" in own:
        assert "inference.ready_timeout_s" not in own
