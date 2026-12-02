# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The secrets hook refuses a file holding a key's value or a literal service-key assignment, names the line and the
variable but never the value, and passes references and placeholders."""

import pathlib

import pytest

from hpcagent_bench import paths
from tests.fresh_module import module_at

check_secrets = module_at(paths.ROOT / "helpers" / "scripts" / "checks" / "check_secrets.py", "check_secrets")

FAKE = "Zq7notarealkey123"
#: Built at run time, so this file itself holds no literal assignment for the hook to refuse.
SERVICE_KEY = "SWISSAI_RESEARCH" + "_API_KEY"


def test_a_key_value_or_literal_assignment_is_refused_without_printing_the_value(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    (secrets / "service.env").write_text(f"export FAKE_RESEARCH_API_KEY={FAKE}\n")
    leaked = tmp_path / "leaked.sh"
    leaked.write_text(f'curl -H "Authorization: Bearer {FAKE}"\n{SERVICE_KEY}=abcd1234efgh\n')
    clean = tmp_path / "clean.sh"
    clean.write_text(
        'SWISSAI_RESEARCH_API_KEY="${SWISSAI_RESEARCH_API_KEY:?}"\nINFERENCE_KEY_ENV=SWISSAI_RESEARCH_API_KEY_1\n'
        'key = os.environ["SWISSAI_RESEARCH_API_KEY_2"]\nSWISSAI_RESEARCH_API_KEY=...\n'
    )
    values = check_secrets.known_values({"HPCAGENT_SECRETS_DIR": str(secrets)})
    assert [message.split(": ", 1)[1] for message in check_secrets.findings(leaked, values)] == [
        "holds the value of FAKE_RESEARCH_API_KEY",
        "assigns SWISSAI_RESEARCH_API_KEY a literal value",
    ]
    assert not list(check_secrets.findings(clean, values))
    assert values == {FAKE: "FAKE_RESEARCH_API_KEY"}
    assert check_secrets.main([str(leaked)]) == 1
    assert FAKE not in capsys.readouterr().err
