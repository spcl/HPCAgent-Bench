#!/usr/bin/env bash
# Operations on the results databases (the SQLite files written by triton_eval.sh / numba_eval.sh).
#
#   ./data.sh merge [--force] OUT.db IN1.db [IN2.db ...]
#   ./data.sh info FILE.db [FILE.db ...]
#
# Run `./data.sh -h` or `./data.sh <command> -h` for details.
#
# Adding a command: write a `cmd_<name>` function (it receives the arguments after the command name,
# handles its own -h, and runs its Python through `run_python`), add one line to `show_help`, and one
# `<name>) ...` entry to the `case` at the bottom.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

die() {
    echo "Error: $*" >&2
    exit 1
}

# Pick the interpreter that can import hpcagent_bench (the commands reuse its results-DB code, so
# the files they write have the current schema and go through the same locking as a benchmark run):
#   1. DATA_PYTHON, if set (e.g. DATA_PYTHON=".venv-x86/bin/python")
#   2. python3, if it can import the package (an activated venv)
#   3. `uv run python` in this repo
PY=()
pick_python() {
    if [ "${#PY[@]}" -gt 0 ]; then
        return
    fi
    if [ -n "${DATA_PYTHON:-}" ]; then
        read -r -a PY <<<"$DATA_PYTHON"
    elif python3 -c 'from hpcagent_bench.support.collect import canon_db' >/dev/null 2>&1; then
        PY=(python3)
    elif command -v uv >/dev/null 2>&1 && [ -f "$SCRIPT_DIR/pyproject.toml" ]; then
        PY=(uv run --project "$SCRIPT_DIR" python)
    else
        die "no Python with hpcagent_bench found: activate its environment, or set DATA_PYTHON"
    fi
}

# run_python ARGS... : run the script on stdin with ARGS as sys.argv[1:].
run_python() {
    pick_python
    "${PY[@]}" - "$@"
}

show_help() {
    cat << 'EOF'
Usage: ./data.sh COMMAND [ARGS]

Operations on the results databases written by triton_eval.sh and numba_eval.sh.

COMMANDS:
  merge   Merge the canon rows of several databases into a new one
  info    Show what a database holds (columns, presets, datatypes, row counts)

Run `./data.sh COMMAND -h` for the details of a command.

ENVIRONMENT:
  DATA_PYTHON   Python command to use instead of the autodetected one
                (default: python3 if it imports hpcagent_bench, else `uv run python`)

EOF
}

# ---------------------------------------------------------------- merge
merge_help() {
    cat << 'EOF'
Usage: ./data.sh merge [--force] OUT.db IN1.db [IN2.db ...]

Merge the canon table (one row per run, framework column, kernel, preset, datatype) of the input
databases into OUT.db, a new file in the current schema. This is what `hpcagent-bench plot` reads.

  - The inputs are never modified.
  - Rows with the same identity in several inputs: the one with the latest timestamp wins
    (a tie goes to the later input). Rows with different identities, e.g. the triton rows of one
    file and the numba rows of another, are all kept.
  - Inputs of an older schema version are accepted when their canon table has all the columns this
    checkout writes (e.g. a database from the pip release, version 40, with a version-42 checkout). Inputs
    of a newer version, or too old to have those columns, are refused (`info` shows each file's version).
  - OUT.db must not exist, unless --force (it is then deleted and rebuilt).
  - A warning is printed when the result mixes presets or datatypes, because plotting such a file
    puts them in one figure.

OPTIONS:
  --force       Replace OUT.db if it exists
  -h, --help    Show this help message

EXAMPLE:
  ./data.sh merge results/merged_L_float32.db \
      results/triton_L_float32.db results/numba_L_float32.db
EOF
}

cmd_merge() {
    local force=0
    local -a files=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -h|--help) merge_help; exit 0 ;;
            --force) force=1; shift ;;
            -*) die "merge: unknown option: $1 (see ./data.sh merge -h)" ;;
            *) files+=("$1"); shift ;;
        esac
    done
    [ "${#files[@]}" -ge 2 ] || die "merge: need OUT.db and at least one input (see ./data.sh merge -h)"

    run_python "$force" "${files[@]}" <<'PY'
import pathlib
import sqlite3
import sys
from collections import Counter

from hpcagent_bench.harness.results_db import SCHEMA_VERSION, SchemaVersionError
from hpcagent_bench.support.collect import canon_db


def fail(message: str) -> None:
    print(f"Error: {message}", file=sys.stderr)
    raise SystemExit(1)


def schema_of(path: pathlib.Path) -> tuple[int, list[str]]:
    """``(user_version, canon columns merge needs but the file lacks)`` of ``path``, opened read-only."""
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        have = {row[1] for row in conn.execute("PRAGMA table_info(canon)")}
    finally:
        conn.close()
    return version, [name for name in canon_db.COLUMNS if name not in have]


force = sys.argv[1] == "1"
out = pathlib.Path(sys.argv[2])
inputs = [pathlib.Path(p) for p in sys.argv[3:]]

for path in inputs:
    if not path.is_file():
        fail(f"input {path} does not exist")
    # Only the canon table is merged. A file of an older schema is fine while its canon table has every column
    # (e.g. 40 vs 42: the versions between add columns to other tables); a newer one may carry columns we'd drop.
    version, missing = schema_of(path)
    if version > SCHEMA_VERSION:
        fail(f"{path} has schema version {version}, newer than this checkout's {SCHEMA_VERSION}; update the checkout")
    if missing:
        fail(f"{path} (schema version {version}) lacks canon column(s) {', '.join(missing)}; too old to merge")
if out.resolve() in {p.resolve() for p in inputs}:
    fail(f"{out} is also an input; the inputs are never modified")
if out.exists() and not force:
    fail(f"{out} exists; pass --force to replace it")

merged: dict[tuple, dict] = {}
conflicts = 0
for path in inputs:
    try:
        rows = canon_db.read(path)
    except SchemaVersionError as exc:
        fail(str(exc))
    print(f"{path}: {len(rows)} canon row(s)")
    for row in rows:
        key = tuple(row[name] for name in canon_db.KEY)
        held = merged.get(key)
        if held is not None:
            conflicts += 1
            if row["ts_ms"] < held["ts_ms"]:
                continue
        merged[key] = row

if not merged:
    fail("the inputs hold no canon rows; nothing to write")

if force and out.exists():
    out.unlink()
out.parent.mkdir(parents=True, exist_ok=True)
written = canon_db.record(out, merged.values())

print(f"{out}: {written} row(s) written ({conflicts} duplicate identit{'y' if conflicts == 1 else 'ies'} resolved by latest timestamp)")
shape = Counter((row["column"], row["preset"], row["datatype"]) for row in merged.values())
for (column, preset, datatype), n in sorted(shape.items()):
    print(f"  {column:<10} preset {preset:<8} {datatype:<9} {n} row(s)")
if len({(preset, datatype) for _, preset, datatype in shape}) > 1:
    print(
        "warning: the result mixes presets/datatypes; a plot of it puts them in one figure",
        file=sys.stderr,
    )
PY
}

# ---------------------------------------------------------------- info
info_help() {
    cat << 'EOF'
Usage: ./data.sh info FILE.db [FILE.db ...]

Show, per database, the canon rows grouped by framework column, preset and datatype: how many
kernels, how many validated, how many failed (status other than ok), and the nodes that measured them.

OPTIONS:
  -h, --help    Show this help message
EOF
}

cmd_info() {
    local -a files=()
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -h|--help) info_help; exit 0 ;;
            -*) die "info: unknown option: $1 (see ./data.sh info -h)" ;;
            *) files+=("$1"); shift ;;
        esac
    done
    [ "${#files[@]}" -ge 1 ] || die "info: need at least one database (see ./data.sh info -h)"

    run_python "${files[@]}" <<'PY'
import pathlib
import sqlite3
import sys
from collections import defaultdict

from hpcagent_bench.harness.results_db import SCHEMA_VERSION, SchemaVersionError
from hpcagent_bench.support.collect import canon_db

status = 0
for name in sys.argv[1:]:
    path = pathlib.Path(name)
    if not path.is_file():
        print(f"{path}")
        print("  Error: no such file", file=sys.stderr)
        status = 1
        continue
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        have = {row[1] for row in conn.execute("PRAGMA table_info(canon)")}
    finally:
        conn.close()
    if version > SCHEMA_VERSION:
        note = f"  (newer than this checkout's {SCHEMA_VERSION}: cannot be merged)"
    elif [name for name in canon_db.COLUMNS if name not in have]:
        note = "  (canon table too old: cannot be merged)"
    elif version < SCHEMA_VERSION:
        note = f"  (older than this checkout's {SCHEMA_VERSION}: can be merged)"
    else:
        note = ""
    print(f"{path}  [schema version {version}{note}]")
    try:
        rows = canon_db.read(path)
    except SchemaVersionError as exc:
        print(f"  Error: {exc}", file=sys.stderr)
        status = 1
        continue
    if not rows:
        print("  no canon rows")
        continue
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["column"], row["preset"], row["datatype"])].append(row)
    print(f"  {'column':<10} {'preset':<8} {'datatype':<9} {'rows':>5} {'validated':>9} {'failed':>6}  nodes")
    for (column, preset, datatype), group in sorted(groups.items()):
        validated = sum(1 for r in group if r["validated"] == 1)
        failed = sum(1 for r in group if r["status"] != "ok")
        nodes = ", ".join(sorted({r["node"] for r in group if r["node"]})) or "-"
        print(f"  {column:<10} {preset:<8} {datatype:<9} {len(group):>5} {validated:>9} {failed:>6}  {nodes}")
raise SystemExit(status)
PY
}

# ---------------------------------------------------------------- dispatch
if [ $# -eq 0 ]; then
    show_help
    exit 1
fi

command="$1"
shift
case "$command" in
    -h|--help|help) show_help ;;
    merge) cmd_merge "$@" ;;
    info) cmd_info "$@" ;;
    *) die "unknown command '$command' (see ./data.sh -h)" ;;
esac
