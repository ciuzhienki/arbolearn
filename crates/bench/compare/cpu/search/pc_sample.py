"""Linux CPU samples of the unmodified Rust extension, outside latency tests.

One benchmark process, one logical CPU, one thread. glibc profil counts only
samples within this process's native extension. No debugger, perf, or privilege
changes, and no process addresses or filesystem paths in the report.
"""

import ctypes as c
import hashlib
import json
import os
import platform
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from _affine_cpu import check_bytes, parser, prepare


def mapping(dll, entry):
    class Info(c.Structure):
        _fields_ = [
            ("filename", c.c_char_p),
            ("base", c.c_void_p),
            ("name", c.c_char_p),
            ("symbol", c.c_void_p),
        ]

    proc = c.CDLL(None, use_errno=True)
    addr = proc.dladdr
    addr.argtypes, addr.restype = (c.c_void_p, c.POINTER(Info)), c.c_int
    info = Info()
    if not addr(getattr(dll, entry), c.byref(info)):
        raise ValueError("could not locate this extension")
    image = Path(os.fsdecode(info.filename)).resolve(strict=True)
    # The mapping can report an underlying device number on layered
    # filesystems. Use the loaded entry point and the file, not st_dev.
    pc = c.cast(getattr(dll, entry), c.c_void_p).value
    ranges = []
    for line in Path("/proc/self/maps").read_text(errors="ignore").splitlines():
        fields = line.split(maxsplit=5)
        if "x" not in fields[1] or len(fields) != 6:
            continue
        lo, hi = (int(x, 16) for x in fields[0].split("-"))
        if lo <= pc < hi and image.samefile(fields[5]):
            ranges.append((lo, hi))
    if len(ranges) != 1:
        raise ValueError("expected one executable mapping of the extension")
    lo, hi = ranges[0]
    if lo < info.base or not 0 < hi - lo <= 128 << 20:
        raise ValueError("unexpected executable section bounds")
    return image, info.base, lo, hi


def profile(run, region, seconds):
    """Collect one histogram and release the timer even if the search fails."""
    if len(os.listdir("/proc/self/task")) != 1:
        raise ValueError("profil requires a single-threaded process")
    if (
        signal.getsignal(signal.SIGPROF) != signal.SIG_DFL
        or any(signal.getitimer(signal.ITIMER_PROF))
        or signal.SIGPROF in signal.pthread_sigmask(signal.SIG_BLOCK, ())
    ):
        raise ValueError("SIGPROF is unavailable")
    _, base, lo, hi = region
    histogram = (c.c_ushort * ((hi - lo) // 2))()
    tick = c.CDLL(None, use_errno=True).profil
    tick.argtypes = [c.POINTER(c.c_ushort), c.c_size_t, c.c_size_t, c.c_uint]
    tick.restype = c.c_int
    calls = 0
    if tick(histogram, c.sizeof(histogram), lo, 65536):
        raise OSError(c.get_errno(), "cannot start glibc profil")
    try:
        interval = signal.getitimer(signal.ITIMER_PROF)[1]
        if not (0 < interval <= 1) or seconds / interval > 32000:
            raise ValueError("unexpected profiling clock")
        start = time.process_time()
        while True:
            out = run()
            calls += 1
            elapsed = time.process_time() - start
            if elapsed >= seconds:
                break
            del out
    finally:
        # On glibc, scale=0 with a nonnull buffer leaves the timer armed.
        if tick(None, 0, 0, 0):
            raise OSError(c.get_errno(), "cannot stop glibc profil")
    if any(signal.getitimer(signal.ITIMER_PROF)):
        raise ValueError("profil did not release its timer")
    pcs = {lo - base + 2 * i: n for i, n in enumerate(histogram) if n}
    return (
        out,
        pcs,
        {
            "calls": calls,
            "cpu_seconds": elapsed,
            "sampling_period_s": interval,
            "extension_hits": sum(pcs.values()),
        },
    )


def symbols(image, addresses):
    # -a also marks the beginning of each inline stack. Source paths
    # are private build details. Retain only function names and line numbers.
    env = dict(os.environ, DEBUGINFOD_URLS="")
    result = subprocess.run(
        ["addr2line", "-a", "-f", "-C", "-i", "-e", str(image)],
        input="".join(f"{pc:#x}\n" for pc in addresses),
        capture_output=True,
        text=True,
        errors="replace",
        check=True,
        env=env,
    )
    stacks = {}
    lines = iter(result.stdout.splitlines())
    current = None
    for line in lines:
        if re.fullmatch(r"0x[0-9a-fA-F]+", line):
            current = int(line, 16)
            if current in stacks:
                raise ValueError("duplicate symbolizer result")
            stacks[current] = []
            continue
        if current is None:
            raise ValueError("unexpected addr2line output")
        # Binutils' Rust demangler may append a compiler hash. The
        # stable path identifies the logical operation across builds.
        function = re.sub(r"::h[a-f0-9]{16}$", "", line)
        if "/" in function or "\\" in function:
            function = "<path omitted>"
        location = next(lines, None)
        if location is None:
            raise ValueError("missing source location")
        m = re.search(r"(?:^|/)([a-zA-Z0-9_.-]+\.rs):(\d+)", location)
        source = f"{m[1]}:{m[2]}" if m else ""
        stacks[current].append((function, source))
    if set(stacks) != set(addresses) or not all(stacks.values()):
        raise ValueError("symbolizer lost samples")
    return stacks


def top(counter, total, count=30):
    return [
        {"name": label, "hits": n, "fraction_of_extension": n / total}
        for label, n in counter.most_common(count)
    ]


def summarize(records, stacks):
    total = 0
    functions, callers, lines = Counter(), Counter(), Counter()
    for pcs, details in records:
        if sum(pcs.values()) != details["extension_hits"]:
            raise ValueError("window lost samples")
        sample = Counter()
        for pc, n in pcs.items():
            trace = stacks[pc]
            inner, line = trace[0]
            outer = trace[-1][0]
            sample[inner] += n
            functions[inner] += n
            callers[outer] += n
            if line:
                lines[f"{inner} {line}"] += n
            total += n
        details["sampled_functions"] = top(sample, details["extension_hits"], count=12)
    if not total or functions["??"] == total:
        raise ValueError("no symbolized samples; use an unstripped native extension")
    return {
        "extension_hits": total,
        "unknown_hits": functions["??"],
        "innermost_functions": top(functions, total),
        "outermost_functions": top(callers, total),
        "source_lines": top(lines, total),
        "windows": [details for _, details in records],
    }


def check_prior(info, prior):
    from _regression.identity import check_workloads

    name = info["case"]
    a = prior["results"][name]["workers"]["A"]
    check_workloads(name, info, a)
    if (
        a["extension_sha256"] != info["extension_sha256"]
        or a["affinity"] != info["cpu_affinity"]
        or any(prior[key] != info[key] for key in ("arch", "cpu_affinity", "seed"))
    ):
        raise ValueError("use the same control extension, CPU and seed")


def main():
    cli = parser(__doc__)
    cli.add_argument("--case", default="uct-multi")
    cli.add_argument(
        "--segments",
        type=Path,
        help="Verify against an exact prior A wheel, CPU and workload",
    )
    cli.add_argument("--windows", type=int, default=3)
    cli.add_argument("--seconds", type=float, default=2, help="CPU seconds per window")
    args = cli.parse_args()
    if not (0.1 <= args.seconds <= 60) or args.windows < 1:
        cli.error("use at least one window of 0.1 to 60 CPU seconds")
    if not sys.platform.startswith("linux") or platform.libc_ver()[0] != "glibc":
        cli.error("requires Linux with glibc")
    affinity, cases = prepare(cli, args, [args.case])
    sys.path.insert(0, str(args.control))
    from _isolated import _loaded_extension, fields
    from _regression.identity import check_workloads
    from arbolearn_native import _native
    from regression import check_outputs

    case = cases[args.case]
    if hasattr(_native, "_cpu_segments"):
        cli.error("use the unmodified control extension")
    binary = _loaded_extension(args.control)
    dll = c.CDLL(str(binary))
    region = mapping(dll, "PyInit__native")
    if not binary.samefile(region[0]):
        raise ValueError("wrong native image")
    with binary.open("rb") as source:
        sha = hashlib.file_digest(source, "sha256").hexdigest()
    info = {
        "case": args.case,
        "seed": args.seed,
        "cpu_affinity": affinity,
        "arch": platform.machine(),
        "extension_sha256": sha,
    }
    run = case.build("rust", None, args.seed, metadata=info)
    if args.segments:
        check_prior(info, json.loads(args.segments.read_text()))
    reference = tuple(x.copy() for x in fields(run()))
    for _ in range(5):
        run()
    records = []
    for _ in range(args.windows):
        out, pcs, meta = profile(run, region, args.seconds)
        check_bytes(reference, fields(out), "sampled search")
        del out
        records.append((pcs, meta))
    offsets = sorted({pc for pcs, _ in records for pc in pcs})
    if not offsets:
        raise ValueError("no extension hits")
    info.update(summarize(records, symbols(binary, offsets)))
    oracle = {}
    numpy = case.build("numpy", None, args.seed, metadata=oracle)
    check_workloads(args.case, info, oracle)
    info["max_abs_error"] = check_outputs(case, reference, fields(numpy()))
    args.output.write_text(json.dumps(info, allow_nan=False, indent=2) + "\n")
    print(args.case, info["extension_hits"], "extension hits, top innermost functions")
    for row in info["innermost_functions"][:12]:
        print(f"{row['fraction_of_extension']:6.1%}", row["hits"], row["name"])


if __name__ == "__main__":
    main()
