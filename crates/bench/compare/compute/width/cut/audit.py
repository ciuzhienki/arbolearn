"""Reconstruct the new panel, exact labels, both readouts, and every recorded cut."""

import hashlib
import json
import math
import runpy
import struct
import sys
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
WIDTH = HERE.parent
ROOT = HERE.parents[5]
TASKS = "LFDR"
SETTINGS = tuple(product((0, 1), (0, 1), (32, 128)))
SCALE = {"L": 2**20, "F": 1, "D": 1, "R": 1024}

# The old game and model suites both have a script named panels.
sys.path.insert(0, str(WIDTH / "backups"))
try:
    import study
finally:
    sys.path.pop(0)
sys.path.insert(0, str(WIDTH / "promises"))
try:
    verify_simple = runpy.run_path(str(WIDTH / "promises/panels.py"))["verify_simple"]
    from world import Stream, World, jobs, require
finally:
    sys.path.pop(0)

boxes = study.decode.boxes


def sha(data):
    return hashlib.sha256(data).hexdigest()


def seed_pair(salt, t, i, attempt):
    key = f"cut/{t}/{i}/{attempt}".encode("ascii")
    return struct.unpack("<QQ", hashlib.sha256(salt + key).digest()[:16])


def identity(task, seed):
    if task in "LF":
        return World(task, seed).key
    return boxes.key(seed) if task == "D" else study.world(seed)


def keys(path):
    commitments = json.loads((HERE / "commitments.json").read_bytes())
    salt = bytes.fromhex(json.loads(path.read_bytes())["screen"])
    require(len(salt) == 16 and sha(salt) == commitments["screen"], "panel commitment")
    seeds, used = set(), set()
    old = json.loads((WIDTH / "promises/reveals.json").read_bytes())
    for line in jobs(old, "dev"):
        task, _, _, seed, play = line.split()
        used.add((task, identity(task, int(seed))))
        seeds.update((int(seed), int(play)))
    for _, shard in study.plans(WIDTH / "backups/reveals.json"):
        for u in shard:
            if u.task in "DR":
                used.add((u.task, identity(u.task, u.seed)))
                seeds.update((u.seed, u.play))
    require(len(used) == 864, "old keys")
    for i, t in product(range(32), TASKS):
        a = 0
        while True:
            seed, play = seed_pair(salt, t, i, a)
            require(seed != play and not seeds.intersection([seed, play]), "seed reuse")
            seeds.update((seed, play))
            pair = t, identity(t, seed)
            if pair not in used:
                break
            a += 1
        used.add(pair)
        yield f"{t} {i} {a} {seed} {play}"


def methods(task, b):
    ordinary = ["C16", "T16", "M16", "W16", "Z"]
    return (
        ordinary
        + {
            "L": ["B4"],
            "F": ["AB", "P16"] if b == 32 else ["AB"],
            "D": ["U4"],
            "R": ["U4", "W4"],
        }[task]
    )


def floating(text):
    x = struct.unpack(">d", int(text, 16).to_bytes(8, "big"))[0]
    require(math.isfinite(x), "nonfinite")
    return x


def direction(t, action, legal):
    if t == "D":
        return (
            1
            if any(legal.intersection(face) == {action} for face in boxes.FACES)
            else -1
        )
    return -1 if t == "F" else 1


def quote(s, enabled, slot, bits, visits, task, labels):
    # Compute the expected accepted value by conditioning on the first offer.
    # Preserve the worker's addition order for exact decisions at near ties.
    fields, *offers = s.split(",")
    e, n, prior, mult, x, y, mover, *bounds = fields.split(":")
    e, n, mover = int(e), int(n), int(mover)
    require(0 <= e < len(slot) and 0 < n <= visits[e], "slot count")
    a = slot[e]
    require((1 << a) & bits, "ineligible")
    base, scale, raw, adjusted = map(floating, (prior, mult, x, y))
    require(scale >= 0 and base <= 0, "log prior or multiplier")
    if offers:
        require(enabled and n > 2 and mover == direction(task, a, set(labels)), "mover")
        terms = []
        total = 0.0
        for item in offers:
            m, value = item.split(":")
            m, value = int(m), floating(value)
            require(m > 0, "empty offer")
            terms.append((m, value))
            total += m * value
        require(sum(m for m, _ in terms) == n - 1, "offer count")
        mean, bonus = total / (n - 1), 0.0
        if len({v for _, v in terms}) > 1:
            for copies, v in terms:
                if v > mean:
                    bonus += copies * (v - mean)
        reward, initial, cached, *bounds = map(floating, bounds)
        outgoing = total * mover
        if task == "D" and mover < 0:
            outgoing += 9 * (n - 1)
        require(abs(reward + (initial + outgoing) / n - cached) < 1e-12, "stale parent")
        expected = cached + mover * (bonus / n)
        accepted = math.fsum(k * max(mean, v) for k, v in terms)
        require(abs((accepted - total) - bonus) < n * 1e-12, "redraw expectation")
        if bounds:
            lo, hi = bounds
            require(
                lo <= hi and raw == min(hi, max(lo, cached)) and task == "D", "bounds"
            )
            expected = min(hi, max(lo, expected))
        else:
            require(raw == cached, "wrong cached estimate")
        require(adjusted == expected, "wrong local correction")
    else:
        require(not bounds and mover == 0 and raw == adjusted, "unexpected price")
        require(not enabled or n <= 2 or task == "D", "missing offers")
    rank = Fraction(base) + Fraction(scale) * Fraction(adjusted)
    shift = abs(raw * SCALE[task] - labels[a]) - abs(adjusted * SCALE[task] - labels[a])
    return e, n, rank, raw, adjusted, scale, shift


def mask(items):
    return sum(1 << a for a in set(items))


@dataclass
class Result:
    action: int
    other: int | None
    visits: int
    rows: int
    steps: int
    moves: int
    probes: int
    admitted: int
    tried: int
    peak: int
    ns: int
    audit: int
    total_ns: int
    loss: str = "direct"
    cuts: list = field(default_factory=list)
    leaders: int = 0
    changes: dict = field(default_factory=dict)
    final: tuple = ()
    proof: int = 0
    pruned: bool = False


def verify_trace(result, method, data, task, labels):
    head, *offers = data.split("|")
    counts, *phases = head.split("/")
    fields, *counts = counts.split(",")
    proof, survivors, stop = map(int, fields.split(":"))
    order, visits = zip(*(map(int, pair.split(":")) for pair in counts), strict=True)
    r = result
    require(
        proof in [0, 1] and len(order) == len(labels) and set(order) == labels.keys(),
        "order",
    )
    require(
        min(visits) >= 0
        and sum(visits) == r.visits
        and max(visits) == r.peak
        and mask(a for a, n in zip(order, visits, strict=True) if n) == r.tried,
        "coverage",
    )
    r.proof = proof
    best = mask(a for a in labels if labels[a] == max(labels.values()))
    live = r.admitted
    r.loss = (
        "admission" if not best & live else "unvisited" if not best & r.tried else ""
    )
    start = 0

    def block(end, enabled, stage):
        nonlocal start
        require(start <= end <= len(offers), "phase boundary")
        group = [
            quote(x, enabled, order, r.admitted, visits, task, labels)
            for x in offers[start:end]
        ]
        start = end
        require(len({q[0] for q in group}) == len(group), "duplicate slot")
        require(len({q[5] for q in group}) <= 1, "changing scale")
        if enabled:
            r.changes[stage] = [q[6] for q in group if q[3] != q[4]]
        return group

    for i, phase in enumerate(phases, 1):
        end, keep = map(int, phase.split(":"))
        group = block(end, method == "C16", f"cut{i}")
        before = mask(order[q[0]] for q in group)
        require(0 < before and before & live == before, "resurrected")
        r.pruned |= before != live
        group.sort(key=lambda q: (q[2], -q[0]), reverse=True)
        k = keep.bit_count()
        require(
            0 < k < len(group) and mask(q[0] for q in group[:k]) == keep,
            "wrong elimination",
        )
        live = mask(order[q[0]] for q in group[:k])
        if not r.loss and not best & live:
            r.loss = "pruned" if not best & before else f"cut{i}"
        r.cuts.append((before, live, tuple((q[0], q[1], q[3], q[4]) for q in group)))
    require(survivors & live == survivors, "unexpected final survivors")
    r.pruned |= survivors != live
    if not r.loss and not best & survivors:
        r.loss = "pruned"

    def check(group, choice):
        if group:
            top = max(group, key=lambda q: (q[1], q[2], -q[0]))
            require(choice == order[top[0]], "readout")
            require(all(visits[q[0]] == q[1] for q in group), "readout count")
            leaders = mask(order[q[0]] for q in group if q[1] == top[1])
            if task != "D":
                require(mask(order[q[0]] for q in group) == r.tried, "missing bidder")
            return leaders
        require(task == "D" and choice in labels, "absent bid")
        return 1 << choice

    require(task == "D" or not (proof or r.pruned), "unexpected pruning")
    ordinary = block(stop, method == "C16", "CC")
    r.final = (order, visits, tuple((q[0], q[3], q[5]) for q in ordinary))
    r.leaders = check(ordinary, r.action)
    if r.other is not None:
        alt = block(len(offers), method == "T16", "TC")
        require(check(alt, r.other) == r.leaders, "changed leaders")
        require(
            [(q[0], q[1], q[3], q[5]) for q in ordinary]
            == [(q[0], q[1], q[3], q[5]) for q in alt],
            "changed evidence",
        )
    require(start == len(offers), "extra comparison")
    if proof:
        require((1 << r.action) & best, "incorrect proof")
    if not r.loss:
        r.loss = (
            "leader"
            if not r.leaders & best
            else "score"
            if not best & (1 << r.action)
            else "hit"
        )


@dataclass
class Case:
    task: str
    i: int
    p: int
    v: int
    b: int
    labels: dict
    trials: dict

    @property
    def span(self):
        return (
            2
            if self.task == "F"
            else max(self.labels.values()) - min(self.labels.values())
        )

    def payoff(self, name):
        if name in ("CT", "TC"):
            a = self.trials[name[0] + "16"].other
        else:
            a = self.trials[name].action
        return self.labels[a]


def decode(row, name, extra, info):
    task, p, v, b, labels, direct, model = info
    code, method, a, other, *values, trace, ns, diag = row.split()
    require(code == "S", "invalid trial")
    require(method == name and int(ns) > 0 and int(diag) >= 0, "decision order")
    require((other != "-") == (name in {"C16", "T16"}), "missing counterfactual")
    times = [int(ns), *(x[0] for x in extra)]
    r = Result(
        int(a),
        None if other == "-" else int(other),
        *map(int, values),
        median(times),
        int(diag) + sum(x[1] for x in extra),
        sum(times),
    )
    require(
        r.action in labels and r.rows > 0 and min(r.moves, r.steps, r.probes) >= 0,
        "choice",
    )
    if name in ("Z", "B4", "AB"):
        require(
            trace == "-" and not any([r.tried, r.peak, r.admitted, r.visits, r.audit]),
            "direct",
        )
        if task in "LF":
            work = f"{r.rows},{r.steps},{r.moves},{r.probes}"
            verify_simple(model, p, v, b, ("D", name, a, work, ns))
        else:
            require(name == "Z" and r.action == direct[p], "direct action")
            require(
                (r.moves, r.steps, r.rows, r.probes)
                == (0, 0, 1, 16 * p if task == "D" else 0),
                "Z price",
            )
        return r
    require(
        0 < r.visits <= b and 0 < r.peak <= r.visits and r.rows <= r.visits + 1,
        "visits",
    )
    require(
        r.admitted.bit_count() == min(len(labels), int(name[1:]))
        and r.admitted & mask(labels) == r.admitted
        and r.tried & r.admitted == r.tried,
        "seats",
    )
    if task in "LF":
        require(r.steps + 1 == r.rows, "serial model")
    elif task == "R":
        require(
            r.steps == 0
            and r.probes == 8 * r.rows
            and 8 + r.rows - 1 <= r.moves <= 8 + 7 * (r.rows - 1),
            "delivery work",
        )
    else:
        copies = 4 if v else 1
        require(
            r.steps == 0
            and r.moves % copies == 0
            and r.probes == p * (r.moves // copies)
            and 16 + r.rows - 1 <= r.moves // copies <= 16 + 15 * (r.rows - 1),
            "box work",
        )
    verify_trace(r, name, trace, task, labels)
    require(r.visits == b or r.proof == 1, "short budget")
    return r


def negative(trials):
    t, c = trials["T16"], trials["C16"]
    if not (t.proof or c.proof or t.pruned or c.pruned):
        require(t.final == c.final, "negative control evidence")
        require(
            t.cuts == c.cuts and [x[1].bit_count() for x in t.cuts] == [8, 4],
            "early cut",
        )
        require(
            t.action == c.other and t.other == c.action and t.leaders == c.leaders,
            "cut negative control",
        )
        require(
            (t.rows, t.steps, t.moves, t.probes)
            == (c.rows, c.steps, c.moves, c.probes),
            "changed work",
        )


def verify(lines, data, scored):
    rows, truth = iter(data.splitlines()), iter(scored.splitlines())
    result = []
    times = []
    seen = set()
    for line in lines:
        t, i, _, seed, play = line.split()
        seed, play = int(seed), int(play)
        clocks = []
        for records in (rows, truth):
            header = next(records).split()
            require(
                header[:-1] == ["H", *line.split()] and int(header[-1]) >= 0,
                "unit header",
            )
            clocks.append(int(header[-1]))
        description = next(truth)
        model = direct = None
        if t in "LF":
            model = World(t, seed)
            labels = model.labels()
            require(
                description == ",".join(f"{a}:{q}" for a, q in labels.items()),
                "model labels",
            )
        else:
            unit = study.Unit(t, int(i), seed, play, b"", 0)
            labels, direct = study.labels_and_prior(unit, description, seen)
        rng = Stream(play)
        for p, v, b in SETTINGS:
            require(next(rows) == f"B {p} {v} {b}", "block")
            jobs = methods(t, b)
            rng.shuffle(jobs)
            repeat = [m for m in jobs if m in ("T16", "C16")]
            times2 = {m: [] for m in jobs}
            for expected in repeat[::-1] + repeat:
                code, name, ns, audit = next(rows).split()
                require(
                    code == "P" and name == expected and min(int(ns), int(audit)) > 0,
                    "clock repeat",
                )
                times2[name].append((int(ns), int(audit)))
            info = t, p, v, b, labels, direct, model
            trials = {m: decode(next(rows), m, times2[m], info) for m in jobs}
            if b == 32 and t in "LD":
                negative(trials)
            result.append(Case(t, int(i), p, v, b, labels, trials))
        for records in (rows, truth):
            code, ns = next(records).split()
            require(code == "E" and int(ns) > 0, "end clock")
            clocks.append(int(ns))
        times.append((t, clocks[0], clocks[2], clocks[1], clocks[3]))
    require(next(rows, None) is None and next(truth, None) is None, "extra observation")
    return result, times
