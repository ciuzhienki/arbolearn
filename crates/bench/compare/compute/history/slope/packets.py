"""Fixed order and accounting for one task on one processor."""

import gzip
import hashlib
import json
import math
import resource
import struct
import subprocess
from dataclasses import dataclass, field
from time import perf_counter_ns

import audit
from design import STOPS, observations, order, require


@dataclass
class Row:
    initial: int
    draw: list
    clocks: dict = field(default_factory=dict)
    report: dict = field(default_factory=dict)
    values: dict = field(default_factory=dict)
    inference: dict = field(default_factory=dict)
    planner: dict = field(default_factory=dict)
    labels: list = field(default_factory=list)


def line(tag, fields):
    require(fields[0] == tag, f"expected {tag}")
    return fields[1:]


def command(task, keys, picks, fraction, dates):
    def ints(stream):
        return ",".join(map(str, stream))

    return "".join(
        f"{task} {init} {a} {b} {ints(order(i, picks))} {fraction} {ints(dates)}\n"
        for i, (init, a, b, *_) in enumerate(keys)
    )


def read(lines, codes, dates, fraction, fingerprint):
    header = list(map(int, line("H", next(lines))))
    checksum, init, *ticks = header
    require(len(ticks) == 16 and min(ticks) > 0 and init > 0, "sampling")
    row = Row(init, ticks)
    fingerprint.update(struct.pack("<Q", checksum))
    for code in codes:
        for t in dates:
            for readout in "LM" if code < 18 else "L":
                number, date, label, ns, hexstring = line("Q", next(lines))
                key = (code, t, readout)
                require(
                    (int(number), int(date), label) == key and int(ns) > 0, "readout"
                )
                raw = bytes.fromhex(hexstring)
                fingerprint.update(raw)
                scores = struct.unpack(">162d", raw)
                require(all(map(math.isfinite, scores)), "scores")
                row.values[key] = scores
                row.inference[key] = int(ns)
        number, initial, *blocks = map(int, line("C", next(lines)))
        require(
            number == code
            and initial >= 0
            and len(blocks) == 32
            and min(blocks[::2]) > 0,
            "fit clocks",
        )
        require(
            min(blocks[1::2]) > 0 if code < 18 else not any(blocks[1::2]), "averaging"
        )
        row.clocks[code] = initial, blocks[::2], blocks[1::2]
        if code in (0, 1, 18):
            steps = []
            for _ in range(192):
                report = list(map(float, line("B", next(lines))))
                d, gg, c, rate, tiny = report
                require(
                    all(map(math.isfinite, report)) and min(gg, c, rate) >= 0,
                    "step values",
                )
                require(tiny in (0.0, 1.0) and (not tiny or c == 0), "underflow")
                require(
                    d <= gg + 1e-12 * (1 + gg) and (code == 0 or d == gg),
                    "signal bound",
                )
                expected = (fraction if code == 18 else 1.0) * (
                    max(0.0, d) / c if c else 0.0
                )
                require(expected == rate, "ratio")
                fingerprint.update(struct.pack("<5d", *report))
                steps.append(report)
            row.report[code] = steps
    return checksum, row


def elapsed(r):
    return r.ru_utime + r.ru_stime


def packet(panel, task, keys, picks, fraction, windows, worker, records, tables):
    name = f"{panel}-{task}"
    path = records / f"{name}.txt.gz"
    timing = records / f"{name}.json"
    dates = sorted(set(STOPS) | {t for t in windows if t})
    batch = command(task, keys, picks, fraction, dates).encode()
    if worker:
        previous = elapsed(resource.getrusage(resource.RUSAGE_CHILDREN))
        start = perf_counter_ns()
        job = subprocess.run([worker], input=batch, stdout=subprocess.PIPE, check=False)
        if job.returncode:
            with (records / f"{name}.partial").open("xb") as out:
                out.write(job.stdout)
            job.check_returncode()
        raw = job.stdout
        wall = perf_counter_ns() - start
        stats = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = elapsed(stats) - previous
        with path.open("xb") as file:
            file.write(gzip.compress(raw, compresslevel=3, mtime=0))
    raw = gzip.decompress(path.read_bytes())
    fingerprint = hashlib.sha256(batch)
    lines = iter(item.split() for item in raw.decode("ascii").splitlines())
    rows = []
    sampled = shared = fitted = averaged = inferred = queries = 0
    labels = count = solve_time = 0
    begin = perf_counter_ns()
    for idx, key in enumerate(keys):
        checksum, row = read(lines, order(idx, picks), dates, fraction, fingerprint)
        frames, row.planner, row.labels, times = observations(
            task, key, checksum, idx == 0
        )
        labels += times[0]
        count += times[1]
        solve_time += times[2]
        if idx == 0:
            for result in audit.check(row, key[0], frames, fraction):
                tables["witness"].append((panel, task, *result))
        sampled += sum(row.draw)
        shared += row.initial
        fitted += sum(i + sum(ts) for i, ts, _ in row.clocks.values())
        averaged += sum(sum(ms) for _, _, ms in row.clocks.values())
        inferred += sum(row.inference.values())
        queries += len(row.inference)
        rows.append(row)
    require(next(lines, None) is None, "trailing records")
    check = perf_counter_ns() - begin
    if worker:
        with timing.open("x") as file:
            print(
                json.dumps(
                    [wall, cpu, stats.ru_maxrss, check, labels, count, solve_time]
                ),
                file=file,
            )
    wall, cpu, peak, check, labels, count, solve_time = json.loads(timing.read_bytes())
    require(
        min(wall, cpu, peak, check, count, solve_time) > 0
        and (labels > 0) == (panel == "development"),
        "times",
    )
    require(wall >= sampled + shared + fitted + averaged + inferred, "clock accounting")
    require(check >= labels + count + solve_time, "review clock")
    n = len(keys)
    fits = n * len(order(0, picks))
    tables["resources"].append(
        (
            panel,
            task,
            n,
            n * 34560,
            n * 8640 if not picks else 0,
            fits,
            fits * 192,
            queries,
            sampled,
            shared,
            fitted,
            averaged,
            inferred,
            labels,
            count,
            solve_time,
            wall,
            cpu,
            peak,
            check,
        )
    )
    return rows, f"{fingerprint.hexdigest()}  {name}\n"
