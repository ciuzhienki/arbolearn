"""Attribute CUDA kernel time to ordinary Burn matrix products.

Each product materializes exactly one output on the host. Its download
delimits a sample. Repacking and layout conversion kernels count too.
"""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from collections import deque
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from control_config import binary_id, cubecl_environment
from control_profile import (
    clock_samples,
    distribution,
    gemm_option,
    kernel_clocks,
    kernel_events,
    product_matcher,
)


def measurements(db, cases, repeat, *, wall_ns, alternating=True):
    """Check the complete, single-stream trace before assigning a duration."""
    if (
        db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_MEMSET'"
        ).fetchone()
        and db.execute("SELECT 1 FROM CUPTI_ACTIVITY_KIND_MEMSET").fetchone()
    ):
        raise ValueError("unexpected product memset")
    kernels = deque(kernel_events(db, stream=True))
    downloads = db.execute(
        "SELECT start,end,bytes,streamId,copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY "
        "ORDER BY start"
    )
    samples = [{"kernel_ns": [], "launches": [], "wall_ns": []} for _ in cases]
    last = 0
    walls = iter(wall_ns)
    for cycle in range(repeat):
        order = range(len(cases))
        if alternating and cycle % 2:
            order = reversed(order)
        for index in order:
            row, case = samples[index], cases[index]
            copy = next(downloads, None)
            if copy is None or copy[2] != 4 * case["m"] * case["n"] or copy[4] != 2:
                raise ValueError("expected one complete product download")
            start, end, _, stream, _ = copy
            names = []
            total = 0
            while kernels and kernels[0][0] < start:
                a, b, source, name = kernels.popleft()
                if not name or source != stream or not last <= a < b <= start < end:
                    raise ValueError("overlapping, unnamed or out-of-stream kernel")
                names.append(name)
                total += b - a
                last = b
            if not names:
                raise ValueError("product without a kernel")
            if names != row.setdefault("kernels", names):
                raise ValueError("kernel sequence changed between repetitions")
            wall = next(walls, None)
            if not wall or wall < total:
                raise ValueError("host sample missing or shorter than the kernels")
            row["kernel_ns"].append(total)
            row["launches"].append(len(names))
            row["wall_ns"].append(wall)
            last = end
    if kernels or next(downloads, None) or next(walls, None) is not None:
        raise ValueError("unattributed product activity")
    return [
        case | row | distribution(row["kernel_ns"])
        for case, row in zip(cases, samples, strict=True)
    ]


def check_provider(rows, symbol):
    """A partial fallback can pass all value checks on a matrix sweep."""
    matches = product_matcher(symbol)
    for r in rows:
        if sum(map(matches, r["kernels"])) != 1:
            dims = (r["m"], r["k"], r["n"])
            transposed = (r["left_t"], r["right_t"])
            raise ValueError(
                f"expected one {symbol!r} product at {dims}, transposed={transposed}, "
                f"saw {r['kernels']}"
            )


def record_precision(rows, errors, *, require_exact):
    """Keep the precision check separate from the timed integer layout check."""
    for row, delta in zip(rows, errors, strict=True):
        if type(delta) is not int or not 0 <= delta <= 0xFFFFFFFF:
            raise ValueError("invalid precision probe")
        if require_exact and delta:
            raise ValueError(
                f"product {row['m']}x{row['k']}x{row['n']} lost {delta} ULP in the f32 probe"
            )
        row["probe_ulp"] = delta


def run(args):
    shapes = args.shape or [
        (1, 127, 19),
        (5, 257, 37),
        (31, 47, 13),
        (63, 95, 129),
        (16, 768, 128),
        (256, 32, 512),
        (384, 256, 11),
        (64, 64, 64),
        (128, 128, 128),
        (256, 256, 256),
        (512, 512, 512),
    ]
    cases = [
        {"m": m, "k": k, "n": n, "left_t": a == "t", "right_t": b == "t"}
        for m, k, n in shapes
        for a, b in args.layout
    ]
    command = [
        "nsys",
        "profile",
        "--sample=none",
        "--cpuctxsw=none",
        "--trace=cuda",
        "--capture-range=cudaProfilerApi",
        "--capture-range-end=stop",
        "--export=sqlite",
        "-o",
        args.output,
        args.program.resolve(),
        json.dumps(cases),
        str(args.repeat),
        str(args.warmup_ms),
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    path = Path(str(args.output) + ".log")
    digest = binary_id(args.program)
    environment = cubecl_environment(digest)
    with (
        path.open("x", encoding="utf-8") as log,
        clock_samples(args.sample_clocks) as samples,
    ):
        subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, CUBECL_ENVIRONMENT=environment),
            check=True,
        )
    if binary_id(args.program) != digest:
        raise ValueError("executable changed during capture")
    records = [
        json.JSONDecoder().raw_decode(line[line.index("{") :])[0]
        for line in path.read_text().splitlines()
        if '"wall_ns"' in line
    ]
    (record,) = records
    if (
        record["backend"] != "gpu"
        or record["build"]["debug_assertions"]
        or record["build"]["autotune"] != args.autotune
        or record["build"]["fusion"] != args.fusion
        or record["order"] != "alternating"
        or record["warmup_ms"] != args.warmup_ms
        or record["cases"] != cases
        or record["repeat"] != args.repeat
        or len(record["wall_ns"]) != len(cases) * args.repeat
    ):
        raise ValueError("unexpected matrix workload or build")
    database = Path(str(args.output) + ".sqlite").resolve().as_uri()
    with closing(sqlite3.connect(database + "?mode=ro&immutable=1", uri=True)) as db:
        rows = measurements(db, cases, args.repeat, wall_ns=record["wall_ns"])
        clocks = kernel_clocks(db, samples)
    record_precision(rows, record["probe_ulp"], require_exact=args.require_f32)
    if args.gemm_symbol is not None:
        check_provider(rows, args.gemm_symbol)
    return {
        "program_sha256": digest,
        "gemm_symbol": args.gemm_symbol,
        "cubecl_environment": environment,
        "build": record["build"],
        "warmup_ms": args.warmup_ms,
        "kernel_clocks": clocks,
        "order": record["order"],
        "results": rows,
        "affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("program", type=Path, help="release build of the products example")
    cli.add_argument(
        "--output", type=Path, required=True, help="fresh Nsight path prefix"
    )
    cli.add_argument("--repeat", type=int, default=32)
    cli.add_argument(
        "--sample-clocks",
        action="store_true",
        help="record NVML SM clocks during kernel measurement",
    )
    cli.add_argument("--warmup-ms", type=int, default=250)
    cli.add_argument(
        "--require-f32",
        action="store_true",
        help="fail if the exact single-term product loses precision",
    )
    cli.add_argument(
        "--autotune", action="store_true", help="require an autotune build"
    )
    cli.add_argument("--fusion", action="store_true", help="require a fusion build")
    cli.add_argument(
        "--shape", type=int, nargs=3, action="append", metavar=("M", "K", "N")
    )
    cli.add_argument(
        "--layout",
        nargs="+",
        choices=["nn", "tn", "nt", "tt"],
        default=["nn", "tn", "nt"],
    )
    gemm_option(cli)
    args = cli.parse_args()
    if args.gemm_symbol == "":
        cli.error("a non-empty kernel symbol is required")
    if (
        args.warmup_ms < 0
        or args.repeat < 1
        or any(min(shape) < 1 for shape in (args.shape or []))
    ):
        cli.error("expected positive dimensions and repeats, nonnegative warmup")
    print(json.dumps(run(args), allow_nan=False))
