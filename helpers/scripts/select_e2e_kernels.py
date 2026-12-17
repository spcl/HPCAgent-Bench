# Copyright 2026 ETH Zurich and the HPCAgent-Bench authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Select the smallest kernel set preserving translator emit coverage.

Measures which translator lines each kernel's emit reaches across targets under coverage, then
greedily covers the union. This is emit coverage, not runtime numerical coverage; remaining
kernels belong in a scheduled full sweep."""

import argparse
import multiprocessing as mp
import pathlib
import sys
import traceback

import pydantic

CHUNK = 20
TIMEOUT_S = 180.0


class CoverageRecord(pydantic.BaseModel):
    """One line of the ``--out`` JSONL: a kernel, the translator lines its emit executed, and how the emit ended
    (``frame``: the last traceback line of a crashed one)."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    kernel: str
    lines: list[tuple[str, int]]
    status: str
    frame: str = ""


def emit_under_coverage(key: str) -> tuple[str, list[tuple[str, int]], str]:
    """Emit one kernel to every target; return the translator lines it executed."""
    import coverage

    from hpcagent_bench import paths
    from hpcagent_bench.emit_bridge import bench_info_tempfile
    from hpcagent_bench.spec import BenchSpec

    root = str(pathlib.Path(paths.BENCHMARKS).parent / "translators")
    # source=, not include=: the repo's own coverage config sets source, and coverage then drops an
    # include= as redundant ("--include is ignored because --source is set") -- measuring the whole
    # package instead of the translators.
    cov = coverage.Coverage(source=[root], data_file=None, branch=False, config_file=False)
    status = "ok"
    cov.start()
    try:
        from hpcagent_bench.translators.numpyto_c import emit as c_emit  # noqa: F401 -- imported for its side effects
        from hpcagent_bench.translators.numpyto_c.dace import emit
        from hpcagent_bench.translators.numpyto_common.frontend import emit_with_inline_fallback, parse_kernel

        spec = BenchSpec.load(key)
        kdir = paths.BENCHMARKS / spec.relative_path
        numpy_py = kdir / f"{spec.module_name}_numpy.py"
        with bench_info_tempfile(spec) as info:
            try:
                emit_with_inline_fallback(lambda: emit.emit_dace(parse_kernel(numpy_py, info)))
            except Exception:  # noqa: BLE001 -- a refusal still covers the lines that decided it
                status = "partial"
    except Exception as exc:  # noqa: BLE001
        status = f"error: {type(exc).__name__}: {exc}"[:120]
    finally:
        cov.stop()
    data = cov.get_data()
    lines: list[tuple[str, int]] = []
    for filename in data.measured_files():
        if not filename.startswith(root):
            continue  # a line outside the translators says nothing about which kernels to keep
        rel = filename[len(root) + 1 :]
        lines.extend((rel, n) for n in (data.lines(filename) or ()))
    return key, lines, status


def worker(keys: list[str], out: "mp.Queue") -> None:
    """Emit each of ``keys`` and put its :class:`CoverageRecord` on ``out`` as a plain dict (a spawned child's
    class is ``__mp_main__``'s, which the parent cannot unpickle), then ``None``."""
    for key in keys:
        try:
            name, lines, status = emit_under_coverage(key)
            out.put(CoverageRecord(kernel=name, lines=lines, status=status).model_dump())
        except BaseException as exc:  # noqa: BLE001
            out.put(
                CoverageRecord(
                    kernel=key,
                    lines=[],
                    status=f"crash: {type(exc).__name__}",
                    frame=traceback.format_exc().strip().splitlines()[-1][:160],
                ).model_dump()
            )
    out.put(None)


def measure(keys: list[str], destination: pathlib.Path) -> None:
    ctx = mp.get_context("spawn")
    with destination.open("w") as handle:
        for start in range(0, len(keys), CHUNK):
            chunk = keys[start : start + CHUNK]
            queue = ctx.Queue()
            proc = ctx.Process(target=worker, args=(chunk, queue))
            proc.start()
            seen = 0
            while seen < len(chunk):
                try:
                    record = queue.get(timeout=TIMEOUT_S)
                except Exception as exc:  # noqa: BLE001 -- a wedged chunk costs the chunk, not the run
                    print(
                        f"select_e2e_kernels: kernels {chunk[0]}..{chunk[-1]} did not report within "
                        f"TIMEOUT_S={TIMEOUT_S}s ({exc}); dropping this chunk",
                        file=sys.stderr,
                        flush=True,
                    )
                    break
                if record is None:
                    break
                handle.write(CoverageRecord.model_validate(record).model_dump_json(exclude_defaults=True) + "\n")
                handle.flush()
                seen += 1
            proc.terminate()
            proc.join()
            print(f"{start + seen}/{len(keys)}", flush=True)


def select(records: list[CoverageRecord]) -> tuple[list[str], int, int]:
    """Greedy set cover: repeatedly take the kernel adding the most uncovered lines."""
    coverage_by_kernel: dict[str, set[tuple[str, int]]] = {r.kernel: set(r.lines) for r in records if r.lines}
    universe: set[tuple[str, int]] = set().union(*coverage_by_kernel.values()) if coverage_by_kernel else set()
    remaining = set(universe)
    chosen: list[str] = []
    while remaining:
        best = max(coverage_by_kernel, key=lambda k: len(coverage_by_kernel[k] & remaining))
        gain = coverage_by_kernel[best] & remaining
        if not gain:
            break
        chosen.append(best)
        remaining -= gain
        del coverage_by_kernel[best]
    return chosen, len(universe), len(universe) - len(remaining)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--select-only", action="store_true", help="skip measuring; re-select from --out")
    args = parser.parse_args()

    from hpcagent_bench.spec import KERNELS

    # The same enumeration test_e2e_numerical.py parametrizes over, so the subset is chosen from
    # exactly the set the sweep runs.
    keys = sorted({key.rsplit("/", 1)[-1] for key in KERNELS})
    if not args.select_only:
        print(f"measuring {len(keys)} kernels", flush=True)
        measure(keys, args.out)

    records = [CoverageRecord.model_validate_json(line) for line in args.out.read_text().splitlines() if line.strip()]
    measured = {r.kernel for r in records if r.status in ("ok", "partial")}
    if unmeasured := sorted(set(keys) - measured):
        print(f"{len(unmeasured)} kernels have no coverage measurement: {unmeasured[:20]}", file=sys.stderr)
        return 1
    chosen, total, covered = select(records)
    print(f"\nkernels measured : {len(records)}")
    print(f"emit lines total : {total}")
    print(f"covered by subset: {covered} ({100.0 * covered / total:.2f}%)" if total else "no coverage")
    print(f"subset size      : {len(chosen)}")
    print("\n".join(f"  {k}" for k in chosen))
    return 0


if __name__ == "__main__":
    sys.exit(main())
