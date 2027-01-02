"""Run one engine per fresh process. No JAX or native import in the driver."""

import hashlib
import multiprocessing
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from functools import cache
from multiprocessing.connection import Connection
from pathlib import Path
from typing import NamedTuple

JIT_REQUIRED = "JAX comparisons require JIT. Unset JAX_DISABLE_JIT or set it to 0."


def _proc_sizes(path, keys):
    values = dict.fromkeys(keys)
    try:
        with path.open(encoding="ascii", errors="replace") as source:
            for line in source:
                name, _, rest = line.partition(":")
                if name in values:
                    fields = rest.split()
                    if len(fields) == 2 and fields[1] == "kB" and fields[0].isdigit():
                        values[name] = int(fields[0]) / 1024
    except OSError:
        pass
    return values


def _linux_peak(folder):
    # VmHWM belongs to this process image. ru_maxrss may include the parent
    # before exec. Linux batches some RSS counters used by status.
    return _proc_sizes(folder / "status", ("VmHWM",))["VmHWM"]


def process_memory(pid):
    """Record the peak counter separately from page totals at observation."""
    folder = Path("/proc") / str(pid)
    peak = _linux_peak(folder)
    # A rollup walks page tables. Read it once outside the measured blocks.
    # Keep both values even if the sampled RSS exceeds the peak counter.
    totals = _proc_sizes(folder / "smaps_rollup", ("Rss", "Anonymous", "AnonHugePages"))
    return {
        "peak_mib": peak,
        "resident_mib": totals["Rss"],
        "anonymous_mib": totals["Anonymous"],
        "anon_huge_mib": totals["AnonHugePages"],
    }


def cuda_libs(pid, *, identities=None):
    """Loaded CUDA images, grouped by library. Return no paths or system IDs.

    One ELF object has several mappings. Count each file only once, including
    hard links, and preserve repeated names when the files are distinct.
    Missing procfs is different from finding no CUDA objects. Optionally
    compare mappings of two live workers on the same host. The caller
    must discard those private file keys before saving any report.
    """
    images = {}
    try:
        with (Path("/proc") / str(pid) / "maps").open(errors="replace") as source:
            for line in source:
                fields = line.strip().split(maxsplit=5)
                if len(fields) != 6 or fields[4] == "0" or "/" not in fields[5]:
                    continue
                name = fields[5].rsplit("/", 1)[1].removesuffix(" (deleted)")
                match = re.fullmatch(
                    r"lib(cuda|cudart|cublas|cublasLt|cudnn(?:_[a-z0-9_]+)?|cufft|curand|cusolver|"
                    r"cusparse|nvrtc|nvJitLink|cupti)\.so(?:\.[0-9]+)*",
                    name,
                )
                if match:
                    by_file = images.setdefault(match[1], {})
                    # Pick a stable alias independently of mapping order.
                    key = fields[3], fields[4]
                    by_file[key] = min(name, by_file.get(key, name))
    except OSError:
        return None
    if identities is not None:
        identities.update({key: frozenset(files) for key, files in images.items()})
    return {
        key: sorted(files.values())
        for key, files in sorted(images.items())
        if not key.startswith("cudnn_")
    }


def compare_cuda_files(left, right):
    """Check shared images without exposing machine-specific identifiers.

    A name is insufficient. For example an unversioned development link and
    a wheel can resolve to different copies with the same SONAME. Only
    compare the libraries actually used by both programs on this host.
    """
    both = left.keys() & right.keys()
    different = sorted(k for k in both if left[k] != right[k])
    duplicates = sorted(
        k
        for k in left.keys() | right.keys()
        if max(len(left.get(k, ())), len(right.get(k, ()))) > 1
    )
    return {
        "shared": sorted(both),
        "different": different,
        "duplicates": duplicates,
        "matched": "cuda" in both and not different and not duplicates,
    }


def peak_mib():
    import resource

    if sys.platform.startswith("linux"):
        peak = _linux_peak(Path("/proc/self"))
        if peak is not None:
            return peak
    divisor = 1024**2 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor


def accelerator(cuda):
    """Record the visible GPU types without machine or user identifiers."""
    if cuda is None:
        return None
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).splitlines()
    except (OSError, subprocess.SubprocessError):
        return None


@contextmanager
def _nvml_device(enabled, symbol):
    """Bind one read-only query when NVML reports exactly one device."""
    if not enabled or not sys.platform.startswith("linux"):
        yield None
        return

    try:
        import ctypes as c

        lib = c.CDLL("libnvidia-ml.so.1")
        start, stop = lib.nvmlInit_v2, lib.nvmlShutdown
        count = lib.nvmlDeviceGetCount_v2
        get = lib.nvmlDeviceGetHandleByIndex_v2
        query = getattr(lib, symbol)
    except (ImportError, AttributeError, OSError):
        yield None
        return
    start.argtypes = stop.argtypes = []
    count.argtypes = [c.POINTER(c.c_uint)]
    get.argtypes = [c.c_uint, c.POINTER(c.c_void_p)]
    if start() != 0:
        yield None
        return
    try:
        devices, handle = c.c_uint(), c.c_void_p()
        # Do not guess which physical GPU CUDA selected on a multi-device host.
        if count(c.byref(devices)) or devices.value != 1 or get(0, c.byref(handle)):
            yield None
            return
        yield c, handle, query
    finally:
        stop()


@contextmanager
def sm_clock(enabled):
    """Read the current SM clock in MHz without starting a CUDA context.

    Sampling is optional. A missing or unsupported NVML returns no reader.
    """
    with _nvml_device(enabled, "nvmlDeviceGetClockInfo") as device:
        if device is None:
            yield None
            return
        c, handle, clock = device
        clock.argtypes = [c.c_void_p, c.c_int, c.POINTER(c.c_uint)]

        def sample():
            mhz = c.c_uint()
            # NVML_CLOCK_SM is domain 1. Never request a clock change.
            if clock(handle, 1, c.byref(mhz)):
                return None
            return mhz.value

        yield sample


@cache
def _nvml_memory(c):
    # Older ctypes versions retain every type passed to POINTER.
    class Memory(c.Structure):
        # nvmlMemory_t for the unversioned query, in ABI order.
        _fields_ = (
            ("total", c.c_ulonglong),
            ("free", c.c_ulonglong),
            ("used", c.c_ulonglong),
        )

    return Memory


@contextmanager
def device_bytes(enabled):
    """Read total bytes in use on a single GPU without starting CUDA.

    Each call samples current usage across all processes. The optional
    reader returns None on a failed sample.
    """
    with _nvml_device(enabled, "nvmlDeviceGetMemoryInfo") as device:
        if device is None:
            yield None
            return
        c, handle, memory = device
        record = _nvml_memory(c)

        memory.argtypes = [c.c_void_p, c.POINTER(record)]

        def sample():
            info = record()
            if memory(handle, c.byref(info)):
                return None
            return info.used

        yield sample


def gpu_mib(pid):
    """Point sample after synchronization. Containers can hide the host PID."""
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        values = []
        for line in output.splitlines():
            owner, _, mib = line.partition(",")
            if owner.strip() == str(pid):
                values.append(int(mib))
        return sum(values) if values else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def fields(result):
    """Send arrays, not objects that import an engine in the other process."""
    import numpy as np

    parts = result if isinstance(result, tuple) else (result,)
    return tuple(np.asarray(part) for part in parts)


def timed(run):
    start = time.perf_counter_ns()
    result = run()
    return time.perf_counter_ns() - start, result


def _loaded_extension(previous):
    from _regression.native import active_package, verified_control

    if previous is not None:
        return verified_control(previous)[1]
    return Path(active_package()._native.__file__).resolve(strict=True)


def measure(pipe, engine, case, cuda, seed, warmup, previous):
    # Each extension must own a fresh interpreter. The previous wheel
    # can have a different ABI or Python wrapper.
    if previous is not None:
        sys.path.insert(0, str(previous))
    start_rss = peak_mib()
    started = time.perf_counter_ns()
    import numpy as np
    from _regression.native import use_control

    context = nullcontext()
    info = {"numpy": np.__version__}
    if engine == "jax":
        import jax
        from _timing import jax_device

        if jax.config.jax_disable_jit:
            raise ValueError(JIT_REQUIRED)
        jax.config.update("jax_enable_x64", True)
        device = jax_device(jax, cuda)
        info.update(jax=jax.__version__, device=device.device_kind, jit_enabled=True)
        context = jax.default_device(device)
    with context, use_control(previous if engine == "rust" else None):
        # Other users of the isolated timer can provide a three-argument builder.
        if getattr(case, "is_affine", False) is True:
            run = case.build(engine, cuda, seed, metadata=info)
        else:
            run = case.build(engine, cuda, seed)
        setup = time.perf_counter_ns() - started
        first, result = timed(run)
        # An engine can return a view of a reusable output buffer. Freeze the
        # first result outside the timer before warmup can overwrite it.
        reference = tuple(value.copy() for value in fields(result))
        del result
        if not reference or not all(np.isfinite(x).all() for x in reference):
            raise ValueError(f"{engine} produced invalid data")
        ready_rss = peak_mib()

        def block(count):
            samples = []
            for _ in range(count):
                elapsed, result = timed(run)
                samples.append(elapsed)
                # Check determinism on the same device, outside the timed call.
                for ref, value in zip(reference, fields(result), strict=True):
                    if ref.dtype != value.dtype or not np.array_equal(ref, value):
                        raise ValueError(f"{engine} produced inconsistent results")
                del result
            return samples

        block(warmup)
        binary = _loaded_extension(previous) if engine == "rust" else None
        pipe.send((True, binary))
        while count := pipe.recv():
            pipe.send(block(count))
        info.update(
            setup_ns=setup,
            first_ns=first,
            initial_peak_mib=start_rss,
            first_peak_mib=ready_rss,
            peak_mib=peak_mib(),
            gpu_resident_mib=None if cuda is None else gpu_mib(os.getpid()),
        )
        if binary is not None:
            with binary.open("rb") as file:
                info["extension_sha256"] = hashlib.file_digest(
                    file, "sha256"
                ).hexdigest()
        pipe.send((info, reference))


class _Worker(NamedTuple):
    connection: Connection
    extension: Path | None

    def __call__(self, count):
        self.connection.send(count)
        return self.connection.recv()


@contextmanager
def worker(engine, case, cuda, seed, warmup, previous=None):
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(
        target=measure, args=(child, engine, case, cuda, seed, warmup, previous)
    )
    process.start()
    child.close()
    try:
        ready, binary = parent.recv()
        if ready is not True:
            raise RuntimeError(f"{engine} failed warmup")
        yield _Worker(parent, binary)
        process.join()
        if process.exitcode:
            raise RuntimeError(f"{engine} exited with code {process.exitcode}")
    except (EOFError, BrokenPipeError) as exc:
        raise RuntimeError(f"{engine} worker failed in {case}") from exc
    finally:
        parent.close()
        if process.is_alive():
            process.terminate()
        process.join()
        process.close()
