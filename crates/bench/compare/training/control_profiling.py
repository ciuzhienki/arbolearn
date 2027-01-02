"""Sample Linux scheduling and delimit optional CUDA or host profiler ranges."""

import ctypes
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class CoreSample:
    cpu: int
    khz: int | None
    siblings: dict[int, tuple[int, ...]] | None


def sibling_ticks(cpu, folder):
    """Keep guest time out of the sum because Linux counts it in user time."""
    try:
        value = (folder / "topology/thread_siblings_list").read_text()
        peers = set()
        for spec in value.strip().split(","):
            left, _, right = spec.partition("-")
            peers.update(range(int(left), int(right or left) + 1))
        peers.remove(cpu)
        if not peers:
            return {}
        ticks = {}
        with Path("/proc/stat").open() as data:
            for line in data:
                key, *values = line.split()
                if (
                    key.startswith("cpu")
                    and key[3:].isdigit()
                    and int(key[3:]) in peers
                ):
                    counts = tuple(map(int, values[:8]))
                    if len(counts) != 8 or min(counts) < 0:
                        return None
                    ticks[int(key[3:])] = counts
        return ticks if ticks.keys() == peers else None
    except (KeyError, OSError, ValueError):
        return None


def pinned_core(worker):
    """Describe a single Linux CPU. A process mask with several CPUs is ambiguous."""
    pid = getattr(worker, "pid", None)
    if sys.platform != "linux" or type(pid) is not int or pid <= 0:
        return None
    try:
        (cpu,) = os.sched_getaffinity(pid)
    except (AttributeError, OSError, ValueError):
        return None
    folder = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    try:
        value = int((folder / "cpufreq/scaling_cur_freq").read_text())
        khz = value if value > 0 else None
    except (OSError, ValueError):
        khz = None
    return CoreSample(cpu, khz, sibling_ticks(cpu, folder))


def report_core(start, end):
    """A tick delta brackets the request. Never assign zero load to missing intervals."""
    if end is None or start.cpu != end.cpu:
        return None
    sample = {
        "cpu": start.cpu,
        "before_khz": start.khz,
        "after_khz": end.khz,
        "siblings": None,
    }
    a, b = start.siblings, end.siblings
    if a is None or b is None or a.keys() != b.keys():
        return sample
    peers = []
    for cpu in sorted(a):
        ticks = [y - x for x, y in zip(a[cpu], b[cpu], strict=True)]
        total = sum(ticks)
        active = total - ticks[3] - ticks[4]
        measured = total > 0 and min(ticks) >= 0
        peers.append(
            {
                "cpu": cpu,
                "active": active if measured else None,
                "total": total if measured else None,
            }
        )
    sample["siblings"] = peers
    return sample


@dataclass(frozen=True)
class ThreadSample:
    name: str
    cpu: int
    wait: int
    slices: int
    started: int | None = None
    processor: int | None = None
    # Instantaneous state is optional context, independent of the counters.
    state: str | None = field(default=None, compare=False)


def placement(task, *, include_state=False):
    """Read the Linux task generation, last CPU, and optional state in one scan."""
    try:
        # Field 2 (comm) can contain whitespace, newlines, and closing parentheses.
        # The tokens after the final ')' start at field 3 (state).
        _, end, rest = (task / "stat").read_bytes().rpartition(b")")
        fields = rest.split()
        if end and len(fields) >= 37:
            start, cpu = int(fields[22 - 3]), int(fields[39 - 3])
            if min(start, cpu) >= 0:
                if not include_state:
                    return start, cpu
                token = fields[0]
                if len(token) == 1 and token.isalpha():
                    return start, cpu, token.decode("ascii")
                return start, cpu, None
    except (OSError, ValueError):
        pass
    return (None, None, None) if include_state else (None, None)


def scheduling(worker):
    """Linux scheduler counters by live thread. Read outside measured calls."""
    stats = {}
    try:
        tasks = list(Path(f"/proc/{worker.pid}/task").iterdir())
    except OSError:
        return stats
    for task in tasks:
        try:
            fields = (task / "schedstat").read_text().split()
            name = (task / "comm").read_text().strip()
            if len(fields) >= 3:
                stats[task.name] = ThreadSample(
                    name,
                    *(int(x) for x in fields[:3]),
                    *placement(task, include_state=True),
                )
        except (OSError, ValueError):
            continue
    return stats


def time_by_thread(before, after):
    # Threads that exited or started mid-sample have no matching window.
    rows = []
    for tid in sorted(before.keys() & after.keys()):
        old, new = before[tid], after[tid]
        if old.name != new.name:
            continue
        if (
            old.started is not None
            and new.started is not None
            and old.started != new.started
        ):
            continue
        cpu, queued, slices = (
            new.cpu - old.cpu,
            new.wait - old.wait,
            new.slices - old.slices,
        )
        if cpu >= 0 and queued >= 0 and cpu + queued > 0 and slices >= 0:
            rows.append(
                {
                    "thread": old.name,
                    "cpu_ms": cpu / 1e6,
                    "runnable_ms": queued / 1e6,
                    "slices": slices,
                    # Endpoints alone cannot establish how much time was spent on a CPU or rule out migration between them.
                    "last_cpu_before": old.processor,
                    "last_cpu_after": new.processor,
                }
            )
            if old.state is not None or new.state is not None:
                rows[-1].update(state_before=old.state, state_after=new.state)
    return sorted(rows, key=lambda row: -row["cpu_ms"])


def nsys_command(output, program, *, whole_graph=False, startup=False):
    return [
        "nsys",
        "profile",
        "--sample=none",
        "--cpuctxsw=none",
        "--trace=cuda,nvtx",
        "--cuda-graph-trace=graph" if whole_graph else "--cuda-graph-trace=node",
        "--cuda-memory-usage=true",
        *(
            []
            if startup
            else ["--capture-range=cudaProfilerApi", "--capture-range-end=stop"]
        ),
        "--export=sqlite",
        "-o",
        output,
        *program,
    ]


def profiler():
    # Nsight Systems starts only after the unmeasured warmup requests.
    cuda = ctypes.CDLL("libcuda.so.1")
    ctx = ctypes.c_void_p()

    def check(status):
        if status:
            raise RuntimeError(f"CUDA profiler driver status {status}")

    check(cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), 0))
    check(cuda.cuCtxPushCurrent_v2(ctx))
    check(cuda.cuProfilerStart())

    def stop():
        check(cuda.cuProfilerStop())
        check(cuda.cuCtxPopCurrent_v2(ctypes.byref(ctx)))
        check(cuda.cuDevicePrimaryCtxRelease_v2(0))

    return stop, None


def host_profile():
    path = os.environ["MCTS_BENCH_PROFILE"].encode()
    block = int(os.environ["MCTS_BENCH_HEAP_BLOCK"])
    lib = ctypes.CDLL(None)
    if not block:
        start = lib.ProfilerStart
        start.argtypes = [ctypes.c_char_p]
        start.restype = ctypes.c_int
        stop = lib.ProfilerStop
        stop.argtypes, stop.restype = [], None
        if not start(path):
            raise RuntimeError("could not start CPU profiling")
        return stop, None
    start, dump, stop = (
        lib.HeapProfilerStart,
        lib.HeapProfilerDump,
        lib.HeapProfilerStop,
    )
    for fn in (start, dump):
        fn.argtypes, fn.restype = [ctypes.c_char_p], None
    stop.argtypes, stop.restype = [], None

    def sample(n):
        if n % block == 0:
            dump(b"completed calls")

    start(path)
    sample(0)
    return stop, sample


def allocator_snapshot(stats):
    keys = (
        "bytes_in_use",
        "peak_bytes_in_use",
        "pool_bytes",
        "peak_pool_bytes",
        "num_allocs",
    )
    return {k: stats[k] for k in keys if k in stats} if stats else None


def self_memory():
    """Only expose the same four numeric counters as the external sampler."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "crates/device/bench"))
    try:
        from _isolated import process_memory
    finally:
        sys.path.pop(0)
    return process_memory("self")


def worker_memory(worker, query):
    """Use the worker's own counters if the parent cannot read its process files."""
    from _isolated import process_memory

    external = process_memory(worker.pid)
    if (
        getattr(worker, "host_memory", False) is not True
        or None not in external.values()
    ):
        return external
    own = query(worker, "host_memory")
    if not isinstance(own, dict) or own.keys() != external.keys():
        raise ValueError("unexpected host memory fields")
    for value in own.values():
        if value is not None and (
            type(value) not in (int, float) or not math.isfinite(value) or value < 0
        ):
            raise ValueError("invalid host memory counter")
    return {k: v if v is not None else own[k] for k, v in external.items()}
