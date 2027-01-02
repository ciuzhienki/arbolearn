"""Check raw executions, independent path counts, and finite costs."""

import gzip
import json
import math
import sys
from hashlib import sha256
from typing import NamedTuple

from runs import HERE, METHODS, PASSES, checked, encode, jobs, require, sha

sys.path.insert(0, str(HERE.parent / "storage"))
try:
    from oracle import DEN, labels
    from panel import direct
    from recount import random_words, shuffled
finally:
    sys.path.pop(0)


class Row(NamedTuple):
    action: int
    physical: int
    stops: int
    groups: tuple
    costs: tuple
    failures: tuple
    times: tuple

    @property
    def steps(self):
        return sum(self.groups)


def recount(cmd, rows, traces):
    """Count distinct state and action pairs directly in eight full trajectories."""
    start = cmd[1:5]
    q, w, mode, key, seed = cmd[5:10]
    actions = cmd[-8:]
    codes = random_words(key)
    weather, demand = (
        shuffled(codes, range(512)) if mode else range(512) for _ in range(2)
    )
    stream = random_words(next(random_words(seed)))
    groups = [[0] * 24 for _ in range(2)]
    totals = [[0] * 8 for _ in range(2)]
    counts = [[0] * 8 for _ in range(2)]
    paid = [0, 0]
    stops = 0

    def snapshot():
        return totals[0] + counts[0] + totals[1] + counts[1] + groups[0] + groups[1]

    require(len(traces) == w, "scenario count")
    for trace in traces:
        before = snapshot()
        states = [start] * 8
        stopped = False
        for k in range(24):
            h = weather[next(stream) >> 55]
            d = demand[next(stream) >> 55]
            shock = 16 if d >= 512 - q else int(d >= 384) - int(d < 128)
            touched = set()
            stopped = stopped or (k > 0 and len(set(states)) == 1)
            for i, state in enumerate(states):
                t, b, g, wet = state
                arm = direct(state) if k else actions[i]
                price = 2 if t < 6 else 6 if t in (6, 7, 8, 17, 18, 19, 20, 21) else 4
                x = b + arm - (price // 2 + 2 + wet + shock)
                fee = (
                    price * arm
                    + (arm - g) ** 2
                    + 2 * max(0, x - 31)
                    + (256 - 32 * x if x < 0 else 0)
                )
                charge = min(31, max(0, x))
                for j in range(1 if stopped else 2):
                    totals[j][i] += fee - (3 * charge if k == 23 else 0)
                    counts[j][i] += x < 0
                    if (state, arm) not in touched:
                        groups[j][k] += 1
                        paid[j] += x < 0
                touched.add((state, arm))
                states[i] = ((t + 1) % 24, charge, arm, int(h >= (128 if wet else 448)))
        stops += stopped
        delta = [a - b for a, b in zip(snapshot(), before, strict=True)]
        require(
            [int(stopped), *delta] == list(map(int, trace.split())), "scenario totals"
        )
    for i, m in enumerate(METHODS):
        r = rows[m]
        j = int(i >= 3)
        require(
            list(r.costs) == totals[j] and list(r.failures) == counts[j],
            "replayed totals",
        )
        if i:
            require(
                list(r.groups) == groups[j]
                and r.physical == paid[j]
                and r.stops == stops * j,
                "replayed groups",
            )


def query(cmd, lines):
    w = cmd[6]
    rows = {}
    for m, line in zip(METHODS, lines, strict=True):
        name, *fields = line.split()
        v = list(map(int, fields))
        require(name == m and len(v) == 48, "query shape")
        r = Row(*v[:3], tuple(v[3:27]), tuple(v[27:35]), tuple(v[35:43]), tuple(v[43:]))
        chosen = cmd[-8:][r.costs.index(min(r.costs))]
        require(
            r.action == chosen
            and r.groups[0] == 8 * w
            and min(r.groups) >= 0
            and all(x >= y for x, y in zip(r.groups, r.groups[1:]))
            and 0 <= r.physical <= sum(r.failures) <= 192 * w
            and min(r.times) > 0
            and 0 <= r.stops <= w
            and all(0 <= x <= 24 * w for x in r.failures),
            "query work",
        )
        rows[m] = r
    plain, scan, dense, stop, fast = rows.values()
    require(
        plain.steps == 192 * w
        and plain.stops == scan.stops == 0
        and plain.physical == sum(plain.failures),
        "plain",
    )
    require(scan[:-1] == dense[:-1] and stop[:-1] == fast[:-1], "group implementation")
    require(
        plain.costs == scan.costs and plain.failures == scan.failures, "full totals"
    )
    require(
        all(
            a - b == x[0] - y[0]
            for x, y in ((plain.costs, stop.costs), (plain.failures, stop.failures))
            for a, b in zip(x, y, strict=True)
        ),
        "relative totals",
    )
    require(
        len({r.action for r in rows.values()}) == 1 and scan.steps >= stop.steps,
        "decision",
    )
    return rows


def offline(cmd, lines):
    reference = labels()
    t = cmd[1]
    rate = cmd[5]
    head = tuple(map(int, lines[0].split()))
    dense = cmd[0] == "table"
    require(
        len(head) == 11
        and min(head[1:6]) > 0
        and (
            head[0] == 24 * 512 * 8 and min(head[6:]) > 0
            if dense
            else 0 < head[0] <= 24 * 512 * 8 and not any(head[6:])
        ),
        "offline work",
    )
    for i, row in enumerate(lines[1:]):
        state = (t, i // 16, i // 2 % 8, i % 2) if dense else cmd[1:5]
        truth = reference[state, rate]
        estimated = list(map(float, row.split()))
        require(
            len(estimated) == 8
            and all(
                math.isfinite(y) and abs(x.cost / DEN - y) <= 1e-8
                for x, y in zip(truth, estimated, strict=True)
            ),
            "offline expectation",
        )
    return head


class Panel(NamedTuple):
    meta: dict
    sizes: tuple
    queries: dict
    states: dict
    references: dict
    digest: str


def read(records, stage, key, selection, freeze, worker):
    salt = checked(stage, key)
    head = records / f"{stage}.json"
    body = records / f"{stage}.jsonl.gz"
    require(
        all(p.is_file() and not p.is_symlink() for p in (head, body)),
        "missing " + stage + " records",
    )
    meta = json.loads(head.read_bytes())
    require(
        encode(meta) == head.read_bytes()
        and meta["stage"] == stage
        and meta["sha256"] == sha(body.read_bytes())
        and meta["selection"] == selection
        and meta["freeze"] == freeze
        and meta["worker"] == worker
        and all(
            type(meta[k]) is int and meta[k] > 0
            for k in ("elapsed_ns", "cpu_ns", "worker_ns", "rss_kib")
        ),
        "record header",
    )
    digest = sha256()
    queries, states, references = {}, {}, {}
    with gzip.open(body, "rb") as stream:
        for line, (label, cmd, n) in zip(stream, jobs(stage, salt), strict=True):
            _, _, lines = json.loads(line)
            require(
                len(lines) == n and encode((label, cmd, lines)) == line, "job mismatch"
            )
            if label[0] == "query":
                summary, traces = lines[: len(METHODS)], lines[len(METHODS) :]
                rows = query(cmd, summary)
                recount(cmd, rows, traces)
                queries[label[1:]] = rows
                states[label[1]] = cmd[1:5]
                fixed = [{m: r[:-1] for m, r in rows.items()}, traces]
            elif label[0] == "size":
                sizes = tuple(map(int, lines[0].split()))
                require(len(sizes) == 4 and min(sizes) > 0, "workspace shape")
                fixed = sizes
            else:
                references[label] = offline(cmd, lines)
                fixed = [references[label][0], *lines[1:]]
            digest.update(encode((label, cmd, fixed)))
    steps = sum(r.steps for rows in queries.values() for r in rows.values())
    steps += sum(row[0] for row in references.values())
    require(
        meta["charged"] == PASSES * steps and meta["worker_peak_kib"] >= 0,
        "collection cost",
    )
    return Panel(meta, sizes, queries, states, references, digest.hexdigest())
