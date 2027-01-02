"""One continuous queue of independent Fresh requests with resident student inputs."""
# usage: flow.py --record FILE [--library FILE --output FILE]

import argparse
import ctypes as ct
import json
import math
import os
import random
from array import array
from base64 import b64decode, b64encode
from bisect import bisect_right
from contextlib import ExitStack
from functools import cache
from hashlib import sha256
from itertools import accumulate
from pathlib import Path
from statistics import median
from time import perf_counter_ns as clock

import service
import trial

# isort: split
from packets import (
    HIGH,
    LOW,
    OUTPUT,
    UNIT,
    WIDTH,
    Packet,
    draw,
    quadrature,
    reference,
    require,
)
from review import encode, percentile, positive
from runtime import Allocations, Device
from samples import complete

B, JOBS = 256, 1024
WORDS = B * OUTPUT
CHECKS = (0, 341, 682, 1023)
HERE = Path(__file__).resolve().parent


def sources():
    return trial.sources() + [
        sha256((HERE / file).read_bytes()).hexdigest()
        for file in ("flow.py", "flow.md")
    ]


@cache
def answer(j, i):
    q = random.Random(50412222 + j * WIDTH + i).randrange(-UNIT, UNIT + 1)
    return round(math.exp(q / UNIT) * 2**24), q


def inputs():
    rng = random.Random(673214)
    for i in range(B):
        p = [1] * WIDTH
        if i % 3 == 1:
            p = [rng.randrange(1, 1025) for _ in p]
        if i % 3 == 2:
            p[rng.randrange(WIDTH)] = WIDTH * 2
        lo, hi = [x * LOW for x in p], [x * HIGH for x in p]
        ends = list(accumulate(hi))
        stops = [a + x - y for a, x, y in zip(ends, lo, hi, strict=True)]
        yield tuple(p), lo, hi, ends, stops


def payload(index, roots):
    rng = random.Random(8300000 + index)
    labels, replies = array("i", [0]) * (2 * B), array("i")
    paid = tickets = 0
    for j, (_, _, _, ends, stops) in enumerate(roots):
        ids, lengths = [], []
        for _ in range(4):
            start = len(ids)
            while True:
                z = rng.randrange(ends[-1])
                i = bisect_right(ends, z)
                ids.append(i)
                if z < stops[i]:
                    break
            lengths.append(len(ids) - start)
        require(len(ids) <= 256, f"overflow at {index} root {j}")
        unique = sorted(set(ids))
        labels[2 * j], labels[2 * j + 1] = len(labels), paid
        labels.append(len(unique))
        labels.extend(lengths)
        labels.extend(unique)
        labels.extend(ids)
        for i in unique:
            replies.extend(answer(j, i))
        paid += len(unique)
        tickets += len(ids)
    return (service.words(labels), service.words(replies)), paid, tickets


def original(index, roots):
    rng = random.Random(8300000 + index)
    result = []
    for j, (prior, lo, hi, _, _) in enumerate(roots):
        p = draw.plan(lo, hi, 4, rng)
        result.append(Packet(prior, p.lists, {i: answer(j, i) for i in p.needs}))
    return result


def queue():
    roots = list(inputs())
    jobs, anchors, unique = [], {}, set()
    total = sha256()
    paid = tickets = size = 0
    for index in range(JOBS):
        job, m, n = payload(index, roots)
        digest = sha256(job[0]).digest()
        require(digest not in unique, "duplicate lists")
        unique.add(digest)
        total.update(digest)
        total.update(sha256(job[1]).digest())
        size += 8 * sum(map(len, job))
        paid += m
        tickets += n
        if index in CHECKS:
            packets = original(index, roots)
            data = service.encode(packets)
            require(
                all(
                    a.tobytes() == data[k].tobytes()
                    for a, k in zip(job, ("plan", "reply"), strict=True)
                ),
                "ticket mismatch",
            )
            anchors[index] = packets
        jobs.append(job)
    return jobs, anchors, [total.hexdigest(), size, paid, tickets]


def sample(callbacks, poll=None):
    durations, clocks = [], []
    start = clock()
    for i, fn in enumerate(callbacks):
        if poll and i % 16 == 0:
            clocks.append(poll())
        t = clock()
        fn()
        durations.append(clock() - t)
    if poll:
        clocks.append(poll())
    return {"total": clock() - start, "calls": durations, "clocks": clocks}


def address(data):
    return data.buffer_info()[0]


def host(jobs, lib, initial, state, quad, results, threads):
    fn = service.library(lib)
    rows = initial[:]
    commands = []
    for i, (plan, reply) in enumerate(jobs):
        args = (
            address(rows),
            address(state),
            address(plan),
            address(reply),
            address(quad),
            address(results) + 8 * i * WORDS,
            None,
            B,
            1,
            1,
            threads,
        )
        commands.append(lambda a=args: fn(*a))
    ct.memset(address(results), 255, len(results) * 8)
    trace = sample(commands)
    trace["digest"] = sha256(results).hexdigest()
    return trace


def sensor(stack):
    lib = ct.CDLL("libnvidia-ml.so.1")
    require(lib.nvmlInit_v2() == 0, "NVML")
    stack.callback(lib.nvmlShutdown)
    handle = ct.c_void_p()
    require(lib.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(handle)) == 0, "device")

    def poll():
        value = ct.c_uint()
        t = clock()
        require(lib.nvmlDeviceGetClockInfo(handle, 1, ct.byref(value)) == 0, "SM clock")
        return value.value, clock() - t

    return poll


def device(jobs, initial, state, quad, results):
    start = clock()
    with ExitStack() as stack:
        gpu = Device(stack, service.source())
        poll = sensor(stack)
        mem = stack.enter_context(Allocations(gpu))
        startup = clock() - start
        before = clock()
        for key, values in (("rows", initial), ("state", state), ("quad", quad)):
            mem.allocate(key, len(values))
            complete(gpu, [mem.bind_copy(key, values, upload=True)])
        for j, name in enumerate(("plan", "reply")):
            mem.allocate(name, max(len(pair[j]) for pair in jobs))
        mem.allocate("results", len(results))

        def slot(i):
            base = mem.buffers["results"][0]
            mem.buffers["slot"] = (ct.c_size_t(base.value + 8 * i * WORDS), WORDS)

        tasks = []
        for i, job in enumerate(jobs):
            slot(i)
            commands = []
            for key, values in zip(("plan", "reply"), job, strict=True):
                mem.buffers["payload"] = (mem.buffers[key][0], len(values))
                commands.append(mem.bind_copy("payload", values, upload=True))
            commands.append(
                mem.bind_kernel(
                    ("delivery_build", B, 128, 0),
                    ["rows", "state", "plan", "reply", "quad", "slot"],
                    [1],
                )
            )
            commands.append(
                mem.bind_kernel(("ticket_step", B, 128, 0), ["rows", "slot"], [])
            )
            tasks.append(lambda c=commands: complete(gpu, c))
        info = {
            "device": gpu.info,
            "startup": startup,
            "buffers": mem.allocated,
            "setup": clock() - before,
        }
        info["gpu"] = sample(tasks, poll)
        out = array("d", [0.0]) * WORDS
        digest, errors, selected = sha256(), [], {}
        for i in range(JOBS):
            slot(i)
            complete(gpu, [mem.bind_copy("slot", out)])
            digest.update(out)
            expected = memoryview(results)[i * WORDS : (i + 1) * WORDS]
            worst = max(
                abs(a - b) if math.isfinite(a - b) else math.inf
                for a, b in zip(expected, out, strict=True)
            )
            require(worst <= 1e-11, "continuous mismatch")
            errors.append(worst)
            if i in CHECKS:
                selected[str(i)] = [
                    b64encode(v[:OUTPUT].tobytes() + v[-OUTPUT:].tobytes()).decode()
                    for v in (expected, out)
                ]
        info["gpu"]["digest"] = digest.hexdigest()
        return {**info, "errors": errors, "selected": selected}


def measured(jobs, anchors, lib):
    require(len(os.sched_getaffinity(0)) == 4, "CPU limit")
    cpu = trial.capture.cpu_info(lib, True)
    require(ct.CDLL(str(lib.resolve())).placements() == 4, "placements")
    first = service.PacketSet("first", anchors[0], {})
    initial, state, quad = first.seeds[1], first.input["state"], quadrature(True)
    results = array("d", [0.0]) * (WORDS * JOBS)
    one = host(jobs, lib, initial, state, quad, results, 1)
    four = host(jobs, lib, initial, state, quad, results, 4)
    require(one["digest"] == four["digest"], "CPU disagreement")
    return {
        "cpu": cpu,
        "one": one,
        "four": four,
        **device(jobs, initial, state, quad, results),
    }


def report(meta, anchors):
    require(
        meta["sources"] == sources()
        and meta["device"]["source"] == sha256(service.source()).hexdigest(),
        "source",
    )
    require(meta["one"]["digest"] == meta["four"]["digest"], "workers")
    require(
        len(meta["errors"]) == JOBS and all(0 <= x <= 1e-11 for x in meta["errors"]),
        "errors",
    )
    for i, packets in anchors.items():
        truth = reference(packets[0])[1] + reference(packets[-1])[1]
        values = meta["selected"][str(i)]
        require(len(values) == 2, "selected pair")
        for s in values:
            actual = array("d", b64decode(s, validate=True))
            require(
                all(abs(x - y) <= 1e-11 for x, y in zip(actual, truth, strict=True)),
                "anchor",
            )
    rows = [
        [
            "method",
            "total_ms",
            "p25_us",
            "median_us",
            "p75_us",
            "p99_us",
            "first_quarter_us",
            "last_quarter_us",
            "first_MHz",
            "last_MHz",
            "min_MHz",
            "max_MHz",
            "poll_us",
        ]
    ]
    for key in ("one", "four", "gpu"):
        trace = meta[key]
        ns = trace["calls"]
        positive(ns, JOBS)
        mhz, overhead = (
            (list(x) for x in zip(*trace["clocks"], strict=True))
            if key == "gpu"
            else ([], [])
        )
        if mhz:
            positive(mhz, JOBS // 16 + 1)
        require(trace["total"] >= sum(ns) + sum(overhead), "service span")
        times = [
            percentile(ns, 25),
            median(ns),
            percentile(ns, 75),
            percentile(ns, 99),
            median(ns[: JOBS // 4]),
            median(ns[-JOBS // 4 :]),
        ]
        clocks = (
            [mhz[0], mhz[-1], min(mhz), max(mhz), sum(overhead) / 1000]
            if mhz
            else ["NA"] * 5
        )
        rows.append([key, trace["total"] / 1e6, *(x / 1000 for x in times), *clocks])
    return encode(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        usage="flow.py --record FILE [--library FILE --output FILE]",
    )
    for key in ("record", "library", "output"):
        parser.add_argument("--" + key, type=Path, required=key == "record")
    args = parser.parse_args()
    if bool(args.library) != bool(args.output):
        parser.error("give both a library and a fresh output for collection")
    start = clock()
    jobs, anchors, totals = queue()
    elapsed = clock() - start
    if args.library:
        require(
            not args.record.exists() and not args.output.exists(),
            "fresh files required",
        )
        print("Queue ready", totals, elapsed, flush=True)
        record = {
            "sources": sources(),
            "queue": totals,
            "queue_ns": elapsed,
            **measured(jobs, anchors, args.library),
        }
        with args.record.open("x") as f:
            print(json.dumps(record, allow_nan=False, sort_keys=True), file=f)
        with args.output.open("xb") as f:
            f.write(report(record, anchors))
    else:
        raw = args.record.read_bytes()
        require(
            sha256(raw).hexdigest() == (HERE / "flow.sha256").read_text().strip(),
            "record",
        )
        record = json.loads(raw)
        require(record["queue"] == totals, "queue input")
        require(
            report(record, anchors) == (HERE / "flow.tsv").read_bytes(), "flow table"
        )
    print(report(record, anchors).decode(), end="")
