"""Regenerate the booking logs, verify measured policies, and account for shared work."""

import gzip
import hashlib
import math
import resource
import struct
import subprocess
from dataclasses import dataclass, field
from time import perf_counter_ns

from tables import analytic, frequencies, population, raw
from witness import replay
from world import (
    BUDGETS,
    FULL,
    GAP,
    MASK,
    evaluate,
    expanded,
    group,
    require,
    tag,
    tickets,
    withheld,
)


@dataclass(frozen=True)
class Estimate:
    key: str
    fit: int
    mean: int
    export: int
    query: int
    clips: int
    values: tuple
    reward: float
    error: float

    def total(self):
        return self.fit + self.export


@dataclass
class History:
    samples: dict = field(default_factory=dict)
    buffer: dict = field(default_factory=dict)
    scores: dict = field(default_factory=dict)
    fits: int = 0
    steps: int = 0
    visits: int = 0
    fit_ns: int = 0
    mean_steps: int = 0
    export_ns: int = 0
    query_ns: int = 0

    def account(self, n, gap, item, shared):
        self.query_ns += item.query
        self.export_ns += item.export
        if not shared or item.key.endswith(".256.M"):
            self.fits += 1
            self.fit_ns += item.fit
            self.mean_steps += item.mean
            steps = int(item.key.split(".")[1]) if item.key.startswith("N") else 0
            self.steps += steps
            self.visits += n * (42 if gap else 56) * (steps or 1)


def stamp(bank):
    number = 0
    for row in bank:
        for bits in struct.unpack(">56Q", struct.pack(">56d", *row)):
            number = (number * 0x100000001B3 + bits) & MASK
    return number


def rotated(values, index):
    start = index % len(values)
    return values[start:] + values[:start]


def keys_for(i, gap, plan):
    if plan:
        return [plan if k == "N" else k for k in rotated(GAP if gap else FULL, i)]
    return [
        f"N{k}.{t}.{letter}"
        for k in rotated(list(range(12)), i)
        for t in (128, 256)
        for letter in "LM"
    ]


def split(key):
    k, steps, name = key.split(".")
    return int(k[1:]), int(steps), name


def read(lines, task, index, keys, plan, sha, stats):
    def get(*args):
        words = next(lines)
        require(words[: len(args)] == list(map(str, args)), str(args))
        return words[len(args) :]

    truth = population(task, "T") if plan else None
    optimal = expanded(truth) if plan else None

    def parse(key, expected=None, clipped=0):
        part = get("P", key)
        fit, mean, export, query, cuts, bits = map(int, part[:6])
        require(
            fit > 0
            and min(mean, export, query) >= 0
            and mean == (split(key)[1] if key.endswith(".M") else 0),
            "clock",
        )
        require(cuts == clipped, "clipping frequency")
        reward, error = map(float, part[6:8])
        data = bytes.fromhex(part[8])
        width = 98 if key == "D" else 28 if key[0] in "EWJBX" else 56
        w = struct.unpack(f">{width}d", data)
        require(len(part) == 9 and all(map(math.isfinite, w)), "continuation")
        if expected is not None:
            require(
                max(abs(x - y) for x, y in zip(expected, w, strict=True)) < 1e-10,
                f"backup {key}",
            )
        policy = expanded(w)
        require(tag(policy) == bits, "query order")
        payoff, changes = evaluate(task, policy, optimal) if plan else (0.0, 0.0)
        require(
            abs(payoff - reward) < 1e-10 and abs(changes - error) < 1e-10,
            "integrated score",
        )
        sha.update(
            key.encode() + data + struct.pack(">QQdd", cuts, bits, reward, error)
        )
        return Estimate(key, fit, mean, export, query, cuts, w, reward, error)

    seed, stream, _ = keys
    require(not get("T", index, seed, stream), "history")
    r = History()
    if plan:
        oracle = parse("O", truth)
        r.scores[0, False, "O"] = oracle
        require(oracle.error < 1e-10, "optimal actions")
        r.account(0, False, oracle, False)
    bank = tickets(task, stream, max(BUDGETS))
    clock = 0
    for n in BUDGETS:
        sample, signature = map(int, get("D", n))
        require(sample > clock and signature == stamp(bank[:n]), "sample bank")
        r.samples[n] = clock = sample
        sha.update(struct.pack(">Q", signature))
        for gap in rotated([False, True] if plan else [False], index):
            (time,) = map(int, get("A", int(gap)))
            require(time >= 0, "buffer clock")
            r.buffer[n, gap] = time
            rows = group(bank, n, gap)
            alias = withheld(rows) if plan and not gap else {}
            counts = frequencies(rows)
            fits = {}
            for key in keys_for(index, gap, plan[n] if plan else None):
                if key.startswith("N"):
                    item = parse(key)
                    fits[key] = item.values
                    if not plan:
                        if key.endswith(".M"):
                            require(
                                item.fit == r.scores[n, gap, key[:-1] + "L"].fit,
                                "shared fit",
                            )
                        if ".256." in key:
                            short = r.scores[n, gap, key.replace(".256.", ".128.")]
                            require(
                                item.fit > short.fit
                                and (not item.mean or item.mean > short.mean),
                                "fit order",
                            )
                elif key in "XBTL":
                    item = parse(key, *analytic(key, gap, counts, n))
                else:
                    values = raw(key, gap, rows)
                    if key in "FW":
                        require(
                            raw(key, False, alias) == values, "changed continuation"
                        )
                    item = parse(key, values)
                if plan:
                    require(item.reward <= oracle.reward + 1e-10, "exceeds optimum")
                r.account(n, gap, item, not plan)
                r.scores[n, gap, key[0] if plan else key] = item
            if index == 0:
                configs = (
                    [split(plan[n])[:2]] if plan else [(k, 256) for k in range(12)]
                )
                for code, end in configs:
                    steps, readouts, err = replay(seed, rows, code, end, fits)
                    require(readouts == (1 if plan else 4), "missing readout")
                    stats["witness"].append(
                        (
                            "screen" if plan else "development",
                            task,
                            n,
                            int(gap),
                            code,
                            steps,
                            readouts,
                            err,
                        )
                    )
    return r


def child():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_stime + usage.ru_utime, usage.ru_maxrss


def collect(panel, task, keys, plan, worker, folder, stats):
    require((panel == "screen") == bool(plan), "selection boundary")
    suffix = "" if not plan else " " + " ".join(plan[n] for n in BUDGETS)
    commands = "".join(
        f"{task} {i} {init} {stream} {panel}{suffix}\n"
        for i, (init, stream, _) in enumerate(keys)
    ).encode()
    path = folder / f"{panel}-{task}.txt.gz"
    if worker:
        cpu0 = child()[0]
        start = perf_counter_ns()
        job = subprocess.run(
            [str(worker)], input=commands, stdout=subprocess.PIPE, check=True
        )
        elapsed = perf_counter_ns() - start
        cpu, peak = child()
        with path.open("xb") as f:
            f.write(gzip.compress(job.stdout, compresslevel=2, mtime=0))
        del job
    data = gzip.decompress(path.read_bytes())
    lines = iter(line.split() for line in data.decode("ascii").splitlines())
    sha = hashlib.sha256(commands)
    begin = perf_counter_ns()
    records = [read(lines, task, i, k, plan, sha, stats) for i, k in enumerate(keys)]
    require(next(lines, None) is None, "trailing data")
    audit = perf_counter_ns() - begin
    begin = perf_counter_ns()
    labels = []
    if panel == "development":
        for _, _, key in keys:
            log = tickets(task, key, 64)
            sha.update(struct.pack(">Q", stamp(log)))
            labels.append(group(log, 64))
    label_ns = perf_counter_ns() - begin if labels else 0
    calls = len(records) * 56 * max(BUDGETS)
    totals = [
        sum(row)
        for row in zip(
            *(
                (
                    max(r.samples.values()),
                    sum(r.buffer.values()),
                    r.fits,
                    r.steps,
                    r.visits,
                    r.fit_ns,
                    r.mean_steps,
                    r.export_ns,
                    r.query_ns,
                )
                for r in records
            ),
            strict=True,
        )
    ]
    billed = sum(totals[:2]) + totals[5] + sum(totals[7:])
    stats["ledger"].append((panel, task, calls, *totals))
    costs = (elapsed, cpu - cpu0, peak, label_ns, audit) if worker else ()
    return records, labels, costs, billed, f"{sha.hexdigest()}  {panel}-{task}\n"
