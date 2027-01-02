"""Verify observed packets with an independent sampler and full recomputation."""

import gzip
import json
from collections import Counter
from typing import NamedTuple

from collect import OUTPUT, sha, verify_inputs
from plan import HERE, RULES, Job, box_step, check, inputs, payload

U = 1 << 64
MASK = U - 1
GOLD = 0x9E3779B97F4A7C15


def mix(x):
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def rotate(x, n):
    return ((x << n) | (x >> (64 - n))) & MASK


def order(seed):
    s = [mix((seed + GOLD * i) & MASK) for i in range(1, 5)]
    indices = list(range(5))
    for k in range(5, 1, -1):
        while True:
            a, b, c, d = s
            x = (rotate((a + d) & MASK, 23) + a) & MASK
            s = [a ^ b ^ d, a ^ b ^ c, c ^ a ^ ((b << 17) & MASK), rotate(b ^ d, 45)]
            j, low = divmod(k * x, U)
            if low >= U % k:
                break
        indices[k - 1], indices[j] = indices[j], indices[k - 1]
    return indices


def encode(state):
    edges, x, y, mover = state
    return ((edges * 16 + x) * 16 + y) * 512 + 216 + mover


def board(code):
    partial, bits = divmod(code, 512)
    check(bits in (216, 217), "size or mover")
    edges, points = divmod(partial, 256)
    check(0 < edges < 2**24 - 1, "edge mask")
    return edges, points // 16, points % 16, bits - 216


def root(job):
    return 320 + job.state[0] if job.task == "Maintenance" else encode(job.state)


def actions(job):
    if job.task == "Maintenance":
        return list(range(3))
    return [i for i in range(24) if not (job.state[0] >> i) & 1]


class Gauge:
    def __init__(self):
        self.logical = [0, 0]
        self.work = [0, 0]
        self.peak = 0
        self.hits = 0
        self.eligible = 0


def trajectory(job, first, code, draw):
    if job.task == "Maintenance":
        _, repair, reset, low, high = job.state
        clock, damage = divmod(code, 8)
        check(2 <= clock <= 40 and clock % 2 == 0, "afterstate request")
        total = 0
        for left in range(clock // 2, 0, -1):
            command = draw(2 * left, damage, False, 3)
            damage = (damage, max(0, damage - 2), 0)[command]
            total += 28 - 3 * damage - (0, repair, reset)[command]
            if left > 1:
                event = draw(2 * left - 1, damage, True, 8)
                delta = 0 if event < low else (2 if event >= 8 - high else 1)
                damage = min(7, damage + delta)
        return total, 0
    state = board(code)
    check((state[0] & job.state[0]) == job.state[0], "lost played edges")
    check(first == 31 or state[0] & (1 << first), "missing first edge")
    available = [e for e in range(24) if not state[0] & (1 << e)]
    while available:
        index = draw(len(available), encode(state), False, len(available))
        state = box_step(state, available.pop(index))
    check(sum(state[1:3]) == 9, "end score")
    return state[1:3]


def simulate(job, rule, packets):
    stats = Gauge()
    results = []
    for number, packet in enumerate(packets):
        base = mix(job.draws ^ number)
        counts = Counter()
        used = set()
        serial = base
        active = rule if len(packet) > 1 else "Plain"
        stats.eligible += len({row[0] for row in packet}) >= 2
        for first, code in packet:
            lane = counts[first]
            counts[first] += 1
            ended = False

            def draw(
                time,
                site,
                chance,
                n,
                active=active,
                first=first,
                base=base,
                lane=lane,
                used=used,
            ):
                nonlocal ended, serial
                stats.logical[chance] += 1
                if job.task == "Maintenance":
                    site += time * 8
                if active == "Join":
                    key = lane, site
                    if key in used:
                        stats.hits += int(not ended)
                        ended = True
                    else:
                        check(not ended, "divergent shared tail")
                        used.add(key)
                stats.work[chance] += int(not ended)
                if active == "Clock":
                    site = 2 * time + chance
                offset = first << 48 if active == "Separate" else 0
                field = (lane << 56) + offset + (site << 6)
                for step in range(64):
                    if active == "Plain":
                        serial = (serial + GOLD) & MASK
                        x = mix(serial)
                    else:
                        x = mix((field + step) ^ base)
                    i, r = divmod(x * n, U)
                    if r >= U % n:
                        return i
                raise AssertionError("unbounded rejection")

            results.append(trajectory(job, first, code, draw))
        stats.peak = max(stats.peak, len(used))
    return results, stats


class Row(NamedTuple):
    pick: int
    requests: int
    choices: int
    shocks: int
    hits: int
    peak: int
    logical_choices: int
    logical_shocks: int
    packets: int
    multi: int
    times: tuple
    check_ns: int


def pairs(data):
    return [tuple(map(int, entry.split(":"))) for entry in data.split()]


def inspect_job(job, stream):
    w, key, *permutation = next(stream).split()
    check(
        w == "W"
        and int(key) == root(job)
        and list(map(int, permutation)) == order(job.order),
        "world",
    )
    choices = actions(job)
    observations = {}
    evidence = {}
    baseline = None
    for kind in ("live", "fixed"):
        for rule in RULES:
            fields = next(stream).split("|")
            marker, name, *raw = fields[0].split()
            check(name == rule and marker == kind[0].upper(), "method order")
            if kind == "live":
                check(len(fields) == 4 and len(raw) == 12, "decision shape")
                pick, n, dec, shock, hits, peak, *times = map(int, raw)
                clock = times.pop()
                visits = pairs(fields[1])
                check(
                    [i for i, _ in visits] == choices and dict(visits)[pick] > 0,
                    "root actions",
                )
                check(
                    sum(x for _, x in visits) == job.budget
                    and all(x >= 0 for _, x in visits),
                    "allowance",
                )
                path = pairs(fields[2])
                check(
                    path[0] == (0, 1) and sum(p for p, _ in path) == job.budget,
                    "placed",
                )
                check(sum(q for _, q in path) == n <= 1 + job.budget, "requested")
                check(
                    all(0 <= q <= p <= job.budget // 32 for p, q in path[1:]),
                    "packet size",
                )
                data = pairs(fields[3])
                check(
                    len(data) == n and data[0][:2] == (31, root(job)),
                    "initial evaluation",
                )
                check(all(tag in choices for tag, *_ in data[1:]), "root tags")
                packets = []
                start = 0
                for _, q in path:
                    if q:
                        packets.append(
                            [(a, b) for a, b, _, _ in data[start : start + q]]
                        )
                        start += q
                if rule == "Plain":
                    baseline = packets
                observed = [(a, b) for _, _, a, b in data]
                evidence[rule] = (pick, fields[1:])
            else:
                check(len(fields) == 2 and len(raw) == 5, "fixed shape")
                dec, shock, hits, peak, clock = map(int, raw)
                packets = baseline
                n = sum(map(len, packets))
                times = ()
                pick = -1
                observed = pairs(fields[1])
            check(all(t > 0 for t in (*times, clock)), "clock")
            reconstructed, tally = simulate(job, rule, packets)
            check(observed == reconstructed, f"rollout {kind} {name}")
            check(
                [dec, shock, hits, peak] == [*tally.work, tally.hits, tally.peak],
                "physical steps",
            )
            observations[kind, rule] = Row(
                pick,
                n,
                dec,
                shock,
                hits,
                peak,
                *tally.logical,
                len(packets),
                tally.eligible,
                tuple(times),
                clock,
            )
        check(evidence["Map"] == evidence["Join"], "changed search")
    check(
        observations["live", "Plain"][1:10] == observations["fixed", "Plain"][1:10],
        "fixed replay",
    )
    return observations


def fingerprint(lines):
    """Retain every native trace field except elapsed times."""
    rows = []
    for line in lines:
        head, *rest = line.split("|")
        fields = head.split()
        if fields[0] == "L":
            fields = fields[:-6]
        elif fields[0] == "F":
            fields = fields[:-1]
        rows.append("|".join([" ".join(fields), *rest]))
    return sha(("\n".join(rows) + "\n").encode())


def verify(records, source, fresh, smoke=None, traces=None):
    verify_inputs(source)
    paths = list(records.iterdir())
    check(
        {p.name for p in paths} == OUTPUT
        and all(p.is_file() and not p.is_symlink() for p in paths),
        "record set",
    )
    hashes = {p.name: sha(p.read_bytes()) for p in paths}
    if not fresh:
        ref = {
            name: value
            for value, name in (
                line.split("  ")
                for line in (HERE / "records.sha256").read_text().splitlines()
            )
        }
        check(hashes == ref, "corrupt records")
    done = json.loads((records / "complete.json").read_bytes())
    check(
        {k: v for k, v in hashes.items() if k != "complete.json"} == done, "completion"
    )
    frozen = json.loads((records / "frozen.json").read_bytes())
    check(
        frozen["source"] == sha((HERE / "source.sha256").read_bytes()),
        "input signature",
    )
    data = payload()
    check(
        set(frozen["hashes"]) == set(data) | {"worker"}
        and len(bytes.fromhex(frozen["hashes"]["worker"])) == 32,
        "worker hash",
    )
    for n, b in data.items():
        check(sha(b) == frozen["hashes"][n], "job list")
    times = json.loads((records / "times.json").read_bytes())
    check(times["affinity"] == 1 and set(times["panels"]) == set(data), "single CPU")
    tests = []
    for item in data["test"].decode().splitlines():
        task, *rest = item.split()
        b, s, d, o, *st = map(int, rest)
        tests.append(Job(task, -1, -1, tuple(st), b, s, d, o))
    rows = {}
    for panel, jobs in {"test": tests, **inputs()}.items():
        raw = (
            gzip.decompress((records / f"{panel}.gz").read_bytes())
            .decode()
            .splitlines()
        )
        if traces is not None:
            traces[panel] = fingerprint(raw)
        lines = iter(raw)
        for job in jobs:
            result = inspect_job(job, lines)
            if panel == "test" and smoke is not None:
                smoke[panel, job] = result
            elif panel != "test":
                rows[panel, job] = result
        check(next(lines, None) is None, "extra data")
    return rows
