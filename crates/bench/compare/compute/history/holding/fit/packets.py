"""Read the unmodified worker output, verify every decision, and recheck empirical policy iteration."""

import gzip
import hashlib
import math
import resource
import struct
import subprocess
from dataclasses import dataclass
from time import perf_counter_ns

from bank import (
    ARMS,
    BUDGETS,
    HISTORIES,
    choose,
    direct,
    ends,
    order,
    pack,
    require,
    value,
)
from replay import replay


@dataclass(frozen=True)
class Estimate:
    setup: int
    fit: int
    avg: int
    export: int
    query: int
    clips: int
    low: float
    high: float
    policy: tuple
    reward: float
    scores: tuple

    @property
    def total(self):
        return self.setup + self.fit + self.avg + self.export + self.query


def child():
    u = resource.getrusage(resource.RUSAGE_CHILDREN)
    return u.ru_utime + u.ru_stime, u.ru_maxrss


def stream(worker, path, phase, cases, active):
    jobs = [
        (c, n) for c in cases for n in (active if c.index % 2 == 0 else active[::-1])
    ]
    data = b"".join(c.packed(n) for c, n in jobs)
    pid = path / f"{phase}.txt.gz"
    clocks = ()
    if worker:
        if jobs:
            cpu0 = child()[0]
            start = perf_counter_ns()
            run = subprocess.run(
                [str(worker), phase], input=data, stdout=subprocess.PIPE, check=True
            )
            elapsed = perf_counter_ns() - start
            cpu, peak = child()
            payload = run.stdout
            clocks = elapsed, cpu - cpu0, peak
        else:
            clocks = 0, 0, 0
            payload = b"not admitted\n"
        with pid.open("xb") as f:
            f.write(gzip.compress(payload, compresslevel=2, mtime=0))
    payload = gzip.decompress(pid.read_bytes())
    if not jobs:
        require(payload == b"not admitted\n", "unrequested optimization")
        payload = b""
    lines = iter(s.split() for s in payload.decode("ascii").splitlines())

    def get(*head):
        line = next(lines)
        require(line[: len(head)] == list(map(str, head)), f"schedule {head}")
        return line[len(head) :]

    return jobs, get, lines, hashlib.sha256(data), clocks


def planners(worker, path, cases):
    jobs, get, lines, sha, timing = stream(worker, path, "plan", cases, BUDGETS)
    start = perf_counter_ns()
    records = {n: [] for n in BUDGETS}
    rounds = {n: [] for n in BUDGETS}
    work = 0
    for c, n in jobs:
        setup, solve, query, steps, err, chosen = get("P", c.index, n)
        setup, solve, query = map(int, (setup, solve, query))
        require(
            setup >= 0
            and solve > 0
            and query >= 0
            and 1 <= int(steps) <= 128
            and 0.0 <= float(err) < 1e-10,
            "policy clock",
        )
        policy = direct(c, n)
        require(pack(policy) == int(chosen), "empirical winner")
        sha.update(bytes(policy))
        rounds[n].append(int(steps))
        records[n].append(
            Estimate(
                setup, solve, 0, 0, query, 0, 0.0, 0.0, policy, float(value(policy)), ()
            )
        )
        work += setup + solve + query
    require(next(lines, None) is None, "extra planner data")
    return records, rounds, sha.hexdigest(), work, (*timing, perf_counter_ns() - start)


def one(get, sha, c, n, stats):
    (setup,) = map(int, get("T", c.index, n))
    require(setup >= 0, "bank clock")
    outputs = {}
    work = setup
    for method, rate in order(c.index):
        time = 0
        previous = 0
        last_low, last_high = math.inf, -math.inf
        for stop in ends(method):
            for kind in "LU":
                t, m, e, k, l, h, q, bits, token = get("Q", method, rate, stop, kind)
                fit, average, export, clips, query, code = map(
                    int, (t, m, e, k, q, bits)
                )
                low, high = float(l), float(h)
                require(
                    min(fit, average, export, query) >= 0
                    and (average > 0) == (kind == "U"),
                    "readout timing",
                )
                require(
                    all(map(math.isfinite, (low, high))) and low <= high, "target range"
                )
                total = 44 * stop * (n if method == "I" else 1)
                require(
                    previous <= clips <= total
                    and low <= last_low
                    and high >= last_high,
                    "target accounting",
                )
                if kind == "L":
                    require(fit > time, "snapshot order")
                    work += fit - time
                    last_low, last_high, previous, time = low, high, clips, fit
                else:
                    require(
                        (fit, clips, low, high)
                        == (time, previous, last_low, last_high),
                        "shared trajectory",
                    )
                raw = bytes.fromhex(token)
                scores = struct.unpack(">44d", raw)
                require(all(map(math.isfinite, scores)), "readout")
                policy = choose(c.order, scores)
                require(pack(policy) == code, "greedy action")
                sha.update(raw + bytes(policy) + struct.pack(">Qdd", clips, low, high))
                outputs[method, rate, stop, kind] = Estimate(
                    setup,
                    fit,
                    average,
                    export,
                    query,
                    clips,
                    low,
                    high,
                    policy,
                    float(value(policy)),
                    scores,
                )
                work += average + export + query
    if c.index == 0:
        stats["witness"].extend(replay(c, n, k, outputs) for k in ARMS)
    return outputs, work


def neural(worker, path, cases, active, stats):
    jobs, get, lines, sha, timing = stream(worker, path, "fit", cases, active)
    start = perf_counter_ns()
    models = {n: [] for n in active}
    work = 0
    for c, n in jobs:
        rec, elapsed = one(get, sha, c, n, stats)
        models[n].append(rec)
        work += elapsed
    require(
        next(lines, None) is None
        and all(len(row) == HISTORIES for row in models.values()),
        "fit schedule",
    )
    return models, sha.hexdigest(), work, (*timing, perf_counter_ns() - start)
