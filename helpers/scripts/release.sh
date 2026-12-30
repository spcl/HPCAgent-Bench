#!/usr/bin/env bash
# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Patch release vX.Y.Z -> vX.Y.(Z+1) (--minor: vX.(Y+1).0) of hpcagent-bench and hpcagent-agent (this repository only; every other
# package releases from its own repository).
#
#   helpers/scripts/release.sh                     # release a clean main equal to origin/main with green CI
#   helpers/scripts/release.sh --without-green-ci  # the same before CI finished (warns)
#   helpers/scripts/release.sh --dry-run           # build and smoke-test the next version; change nothing
#   helpers/scripts/release.sh --minor             # minor release vX.(Y+1).0; combines with the flags above
#
# Order: move our packages' `>=` pins to their newest PyPI releases (in the release commit, no pull request), bump the versions (unless pyproject.toml already holds an untagged version), commit and tag locally, build
# + check + smoke-test the dists, upload them to PyPI, and only then push main and the tag and create the GitHub
# release. A failure after the upload began keeps the dists and prints how to finish. One before it leaves nothing pushed:
# `git reset --hard origin/main && git tag -d vX.Y.Z` undoes it. The CHANGELOG's top "## Unreleased" section (or a
# staged "## X.Y.Z (unreleased)") becomes "## X.Y.Z (<today's date>)". Needs gh, uv and the checkout's .venv
# (uv sync); TWINE_USER and TWINE_TOKEN in the environment.
set -euo pipefail
ulimit -c 0

die() { echo "release.sh: $*" >&2; exit 1; }
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${root}"
SLUG="spcl/HPCAgent-Bench"
PY="${root}/.venv/bin/python"
[[ -x "${PY}" ]] || die "no ${PY}: run uv sync"

dry=0
without_ci=0
minor=0
for arg in "$@"; do
    case "${arg}" in
        --dry-run) dry=1 ;;
        --without-green-ci) without_ci=1 ;;
        --minor) minor=1 ;;
        *) die "usage: $0 [--minor] [--dry-run] [--without-green-ci]" ;;
    esac
done

[[ "$(git branch --show-current)" == main ]] || die "not on main"
[[ -z "$(git status --porcelain)" ]] || die "the working tree has uncommitted changes"
git fetch -q origin main --tags
[[ "$(git rev-parse HEAD)" == "$(git rev-parse origin/main)" ]] || die "main is not origin/main; pull or push first"
((dry)) || [[ -n "${TWINE_USER:-}" && -n "${TWINE_TOKEN:-}" ]] || die "TWINE_USER and TWINE_TOKEN must be set"
export -n TWINE_USER TWINE_TOKEN  # the upload alone gets them
if ! gh run list -R "${SLUG}" -c "$(git rev-parse HEAD)" -w CI --json conclusion -q '.[].conclusion' | grep -qx success; then
    ((without_ci || dry)) || die "no green CI run on $(git rev-parse --short HEAD) (--without-green-ci releases anyway)"
    echo "release.sh: WARNING: $(git rev-parse --short HEAD) has no green CI run" >&2
fi

old="$("${PY}" -c 'import tomllib; print(tomllib.load(open("pyproject.toml", "rb"))["project"]["version"])')"
[[ "${old}" =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)$ ]] || die "version '${old}' is not X.Y.Z"
# A version with no tag yet was staged ahead (a minor bump, say) and is released as written; else the patch moves.
if git rev-parse -q --verify "refs/tags/v${old}" >/dev/null && ((minor)); then
    new="${BASH_REMATCH[1]}.$((BASH_REMATCH[2] + 1)).0"
elif git rev-parse -q --verify "refs/tags/v${old}" >/dev/null; then
    new="${BASH_REMATCH[1]}.${BASH_REMATCH[2]}.$((BASH_REMATCH[3] + 1))"
else
    new="${old}"
fi
tag="v${new}"
git rev-parse -q --verify "refs/tags/${tag}" >/dev/null && die "tag ${tag} exists already"
echo "=== hpcagent-bench ${old} -> ${new} ==="

# Our packages' `>=` bounds rise to their newest PyPI releases, and a [tool.uv.sources] git pin of one of them goes; the
# bumps ride in the release commit (same rule as helpers/release_patch.sh of our other repositories).
bumps="$("${PY}" - 0 <<'EOF'
import json
import pathlib
import re
import sys
import time
import tomllib
import urllib.error
import urllib.request

from packaging.version import Version

OURS = ["dace-extended", "dace-fortran", "fp-arena", "dace-relayout", "dace-alloy", "dace-tactics", "hpcagent-bench"]
dry = sys.argv[1] == "1"
path = pathlib.Path("pyproject.toml")
text = path.read_text()
own = tomllib.loads(text)["project"]["name"]


def newest(name: str) -> str:
    """The newest PyPI version of ``name``, or "" while it has none (the query string skips the CDN's stale copy)."""
    try:
        with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json?fresh={time.time_ns()}") as reply:
            return json.load(reply)["info"]["version"]
    except urllib.error.HTTPError:
        return ""


for name in OURS:
    if name == own:
        continue
    bound = re.compile(rf'(["\']{re.escape(name)}(?:\[[^\]]*\])?>=)([0-9][0-9a-z.]*)')
    source = re.compile(rf'^{re.escape(name)} = \{{ git = "([^"]+)", (?:rev|tag|branch) = "([^"]+)" \}}\n', re.MULTILINE)
    if not bound.search(text) and not source.search(text):
        continue
    version = newest(name)
    if not version:
        continue
    for match in bound.finditer(text):
        if match.group(2) == version:
            continue
        if Version(match.group(2)) > Version(version):
            sys.exit(f"release: {name}>={match.group(2)} is required, and PyPI still answers {version}")
        print(f"{name}>={match.group(2)} -> >={version}")
    text = bound.sub(rf"\g<1>{version}", text)
    match = source.search(text)
    if match is not None:
        print(f"{name} source git {match.group(2)[:12]} -> PyPI {version}")
        text = text[: match.start()] + text[match.end() :]
# A sources table left empty goes too, with the comment lines right above it
text = re.sub(r"(?:^#[^\n]*\n)*^\[tool\.uv\.sources\]\n(?=\n|\[|\Z)", "", text, flags=re.MULTILINE)
if not dry:
    path.write_text(text)
EOF
)"
[[ -z "${bumps}" ]] || printf '=== our packages: newest releases ===\n%s\n' "${bumps}"

# The three versions, and the floors the bench puts on the agent package and the adapter on the bench.
for file in pyproject.toml agent/pyproject.toml adapters/hpcagent_bench/pyproject.toml; do
    sed -i "0,/^version = \"${old}\"$/s//version = \"${new}\"/" "${file}"
done
sed -i "s/\"hpcagent-agent>=${old}\"/\"hpcagent-agent>=${new}\"/" pyproject.toml
sed -i "s/\"hpcagent-bench>=${old}\"/\"hpcagent-bench>=${new}\"/" adapters/hpcagent_bench/pyproject.toml
for expect in "pyproject.toml:^version = \"${new}\"$" "agent/pyproject.toml:^version = \"${new}\"$" \
    "adapters/hpcagent_bench/pyproject.toml:^version = \"${new}\"$" "pyproject.toml:\"hpcagent-agent>=${new}\"" \
    "adapters/hpcagent_bench/pyproject.toml:\"hpcagent-bench>=${new}\""; do
    grep -q "${expect#*:}" "${expect%%:*}" || die "${expect%%:*} lacks ${expect#*:}"
done
uv lock -q ${bumps:+--refresh}
# The Harbor adapter's committed metadata carries the version (tests/test_harbor_adapter_registry.py).
# The version comes from the installed packages. A bare `uv run` would first replace the CPU frameworks by CUDA ones.
uv sync -q --frozen --inexact --extra cpu --python "${PY}"
"${PY}" -m hpcagent_bench.export.harbor metadata > adapters/hpcagent_bench/adapter_metadata.json
if grep -q "^## ${new} (unreleased)$" CHANGELOG.md; then
    sed -i "s/^## ${new} (unreleased)$/## ${new} ($(date +%F))/" CHANGELOG.md
elif grep -q "^## Unreleased$" CHANGELOG.md; then
    sed -i "s/^## Unreleased$/## ${new} ($(date +%F))/" CHANGELOG.md
else
    die "CHANGELOG.md has neither '## Unreleased' nor '## ${new} (unreleased)' on its own line"
fi
git add -A
git commit -q -m "Release ${tag}" ${bumps:+-m "${bumps}"}
git tag -a "${tag}" -m "hpcagent-bench ${new}"

# Build from the tagged commit (git archive: untracked files never reach a wheel), check, smoke-test.
work="$(mktemp -d "${HOME}/.cache/hpcagent-bench-release.XXXXXX")"  # the smoke venv is GBs: not a /tmp tmpfs
trap 'rm -rf "${work}"' EXIT
mkdir -p "${work}/src" "${work}/dist" "${work}/smoke-tests"
git archive --format=tar HEAD | tar -x -C "${work}/src"
uv build -q --python "${PY}" --out-dir "${work}/dist" "${work}/src"
# uv_build 0.14 is the first to write POSIX (pax) sdist headers (--force-pep517: uv's built-in copy is older). The
# floor in agent/pyproject.toml stays at the images' uv (agent/harness/pins.env), which builds the agent offline.
uv build -q --force-pep517 --python "${PY}" --out-dir "${work}/dist" --build-constraint <(echo "uv_build>=0.14") "${work}/src/agent"
dists=("${work}"/dist/*)
uvx twine check --strict "${dists[@]}"
# PyPI requires POSIX (pax) sdists: a GNU tar header ("ustar  \0" magic) fails the release here.
"${PY}" - "${work}"/dist/*.tar.gz <<'EOF'
import gzip
import sys

for path in sys.argv[1:]:
    data = gzip.open(path).read()
    gnu = any(data[i + 257 : i + 265] == b"ustar  \0" for i in range(0, len(data) - 512, 512))
    assert not gnu, f"{path} uses GNU tar headers: PyPI wants pax sdists"
EOF
# No binaries, files over 1 MiB, or repo-level tests/experiments/containers in the wheel.
"${PY}" - "${work}"/dist/hpcagent_bench-"${new}"-*.whl <<'EOF'
import sys
import zipfile

BINARY = (".so", ".o", ".a", ".dll", ".dylib", ".db", ".sqlite", ".sif", ".sqsh", ".pkl", ".pt", ".bin")
TREES = ("tests/", "experiments/", "containers/")
infos = zipfile.ZipFile(sys.argv[1]).infolist()
flagged = [i.filename for i in infos if i.filename.endswith(BINARY) or i.file_size > 1 << 20 or i.filename.startswith(TREES)]
if flagged:
    sys.exit("wheel holds:\n  " + "\n  ".join(flagged))
EOF

# Smoke: both wheels in a fresh venv with their PyPI dependencies, as a pip user gets them; import, one native
# grade, the CLI and three pure test files.
cat > "${work}/pyproject.toml" <<EOF
[project]
name = "release-smoke"
version = "0"
requires-python = ">=3.12"
dependencies = ["hpcagent-bench[dace-extended]", "hpcagent-agent", "pytest"]

[tool.uv]
package = false
override-dependencies = ["dace ; sys_platform == 'never'"]

[tool.uv.sources]
hpcagent-bench = { path = "$(ls "${work}"/dist/hpcagent_bench-"${new}"-*.whl)" }
hpcagent-agent = { path = "$(ls "${work}"/dist/hpcagent_agent-"${new}"-*.whl)" }
EOF
(cd "${work}" && UV_PROJECT_ENVIRONMENT="${work}/smoke" uv sync -q --python "${PY}")
smoke="${work}/smoke/bin/python"
(
    # Grading needs the OpenMP launch env (read at numpy import) and the hard stack limit.
    eval "$("${smoke}" -c 'from hpcagent_bench.flags import openmp_launch_env as e; print(" ".join(f"export {k}={v};" for k, v in e().items()))')"
    ulimit -s "$(ulimit -H -s)"
    # Hidden-test grading derives its seeds from a judge key: the smoke grades under a fresh one.
    HPCAGENT_BENCH_JUDGE_KEY="$("${smoke}" -c 'import secrets; print(secrets.token_hex(32))')"
    export HPCAGENT_BENCH_JUDGE_KEY
    cp "${work}/src/tests/"{test_output_args.py,test_perf_protocol.py,test_distributions.py} "${work}/smoke-tests/"
    printf '[pytest]\nmarkers =\n    real_fuzz\nfilterwarnings =\n    error\n' > "${work}/smoke-tests/pytest.ini"
    cd "${work}/smoke-tests"
    "${smoke}" - "${new}" "${work}/smoke" <<'EOF'
import sys

import hpcagent_bench
from hpcagent_bench.categories import Baseline, Language, Preset
from hpcagent_bench.harness import preflight

version, venv = sys.argv[1:]
assert hpcagent_bench.__file__.startswith(venv), f"imported from {hpcagent_bench.__file__}, not the wheel"
assert hpcagent_bench.__version__ == version, (hpcagent_bench.__version__, version)
assert not preflight.check_dace_pipeline(), preflight.check_dace_pipeline()
from hpcagent_agent import prompt_blocks
from hpcagent_bench import prompt_build

assert str(prompt_blocks.PROMPTS).startswith(venv), f"prompt texts from {prompt_blocks.PROMPTS}, not the wheel"
for overlay in prompt_build.builtin_overlays():
    assert prompt_blocks.render(prompt_build.resolve_layers([overlay])).strip(), overlay
SOURCE = """#include <stdint.h>
void scaled_add_fp64(const double *restrict x, double *restrict y, const int64_t LEN_1D, const double alpha,
                     uint8_t *restrict workspace, const int64_t workspace_size) {
    for (int64_t i = 0; i < LEN_1D; ++i) y[i] += alpha * x[i];
}
"""
score = hpcagent_bench.score("scaled_add", SOURCE, language=Language.C, preset=Preset.S, baseline=Baseline.C)
assert score.correct, score
EOF
    "${work}/smoke/bin/hpcagent-bench" --version
    "${smoke}" -m pytest -q -p no:cacheprovider .
)

if ((dry)); then
    git tag -d "${tag}" >/dev/null
    git reset -q --hard origin/main
    echo "dry run OK: ${tag} builds and passes the smoke; nothing kept"
    exit 0
fi
git fetch -q origin main
[[ "$(git rev-parse HEAD^)" == "$(git rev-parse origin/main)" ]] || die "origin/main moved during the build; nothing uploaded"
# PyPI takes a file name once: a rebuild after half an upload has other hashes, so these files stay until all is done.
trap 'echo "release.sh: stopped after the upload began. Finish by hand with the files in ${work}/dist: twine upload --skip-existing, git push --atomic origin main refs/tags/${tag}, gh release create ${tag}" >&2' EXIT
TWINE_USERNAME="${TWINE_USER}" TWINE_PASSWORD="${TWINE_TOKEN}" uvx twine upload --non-interactive "${dists[@]}"
git push -q --atomic origin main "refs/tags/${tag}"  # a branch can share the tag name
gh release create "${tag}" -R "${SLUG}" --verify-tag --title "HPCAgent-Bench ${new}" --generate-notes "${dists[@]}"
trap - EXIT
rm -rf "${work:?}"
echo "released https://github.com/${SLUG}/releases/tag/${tag} and https://pypi.org/project/hpcagent-bench/${new}/"
