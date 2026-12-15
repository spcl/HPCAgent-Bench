# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The inference role serves a model snapshot only once every safetensors shard is whole (job 807005: SGLang read
shards snapshot_download had returned and stopped on "incomplete metadata, file not fully covered"). The check lives
in run_cluster.sh's snapshot heredoc, which runs on the inference image's python (no hpcagent_bench there)."""

import ast
import json
import pathlib
import re
from collections.abc import Callable

import pytest

from hpcagent_bench import paths

RUN_CLUSTER = paths.ROOT / "hpcagent_bench" / "cluster" / "run_cluster.sh"


def short_shards_function() -> Callable[[pathlib.Path], list[str]]:
    """``short_shards`` as the heredoc defines it."""
    text = RUN_CLUSTER.read_text()
    match = re.search(r"model_path=\"\$\(SNAPSHOT_TASK=.*?<<'PY'\n(?P<body>.*?)\nPY\n", text, re.DOTALL)
    assert match, "the snapshot heredoc moved: update this test"
    tree = ast.parse(match["body"])
    (function,) = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "short_shards"]
    namespace: dict[str, object] = {"json": json, "pathlib": pathlib}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(RUN_CLUSTER), "exec"), namespace)  # noqa: S102
    found = namespace["short_shards"]
    assert callable(found)
    return found


def write_shard(path: pathlib.Path, tensor_bytes: int, written: int) -> None:
    """A safetensors file declaring one float32 tensor of ``tensor_bytes`` bytes, of which ``written`` are on disk."""
    header = json.dumps({"w": {"dtype": "F32", "shape": [tensor_bytes // 4], "data_offsets": [0, tensor_bytes]}})
    path.write_bytes(len(header).to_bytes(8, "little") + header.encode() + bytes(written))


@pytest.mark.parametrize(
    ("written", "short"), [(64, []), (32, ["model-00002.safetensors"])], ids=["whole", "truncated"]
)
def test_a_shard_counts_as_whole_only_when_its_size_covers_the_last_tensor(
    tmp_path: pathlib.Path, written: int, short: list[str]
) -> None:
    write_shard(tmp_path / "model-00001.safetensors", 64, 64)
    write_shard(tmp_path / "model-00002.safetensors", 64, written)
    assert short_shards_function()(tmp_path) == short


def test_a_shard_whose_header_is_cut_off_is_short(tmp_path: pathlib.Path) -> None:
    (tmp_path / "model-00001.safetensors").write_bytes((400).to_bytes(8, "little") + b'{"w": {"dtype"')
    assert short_shards_function()(tmp_path) == ["model-00001.safetensors"]
