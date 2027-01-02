"""Audit raw masks, paid prefixes, exact posterior values, and both decisions."""

import csv
import gzip
import hashlib
import json
import math
import sys
from functools import cache
from itertools import combinations_with_replacement, pairwise
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(0, str(HERE.parent / "precision"))

import allocation as initial
from oracle import Stream
from plan import digest, require
from policy import LIMIT, Proposal, optimize, survival

sys.path.insert(0, str(HERE))
SIZES = {"dev": 192, "validation": 192, "blind-a": 2112, "blind-b": 2112}
BLIND = ("blind-a", "blind-b")
BUDGETS = (16, 32)
METHODS = ("keep", "fixed", "spread", "count", "room", "gain", "stop", "fixed-stop")
SCALE = math.lcm(22, 34)


def word(text):
    return int(digest(text.encode("ascii"))[:16], 16)


def seed(salt, index):
    return word(f"increment:{salt}:{index}")


def drift(seed_value):
    return word(f"increment-drift:{seed_value}")


def salts(path):
    values = json.loads(path.read_text())
    locks = json.loads((HERE / "commitments.json").read_text())
    require(set(values) == set(locks) == set(SIZES), "seed identifiers")
    used = set()
    for panel, salt in values.items():
        require(
            len(salt) == 64
            and bytes.fromhex(salt).hex() == salt
            and digest(salt.encode()) == locks[panel],
            "seed commitment",
        )
        for i in range(SIZES[panel]):
            s = seed(salt, i)
            used.update((s, drift(s)))
    require(len(used) == 2 * sum(SIZES.values()), "repeated seed")
    return values


@cache
def shapes(budget):
    return tuple(
        sorted(
            "".join(map(str, reversed(pattern)))
            for pattern in combinations_with_replacement(range(5), 8)
            if sum(pattern) * 4 == budget
        )
    )


def jobs(panel, i, chosen):
    if panel not in BLIND:
        for b in BUDGETS:
            options = shapes(b) if panel == "dev" else chosen[str(b)]
            for code in options:
                yield b, "shape", code
        return
    for b in BUDGETS if (i // 8) % 2 == 0 else BUDGETS[::-1]:
        for offset in (0, 1, 7, 2, 6, 3, 5, 4):
            name = METHODS[(i + offset) % 8]
            if name == "spread":
                code = ("1" * (b // 4)).ljust(8, "0")
            elif name in ("fixed", "count", "fixed-stop"):
                code = chosen[str(b)]
            else:
                code = "-"
            yield b, name, code


def tasks(panel, salt, chosen):
    yield panel
    for i in range(SIZES[panel]):
        yield "\t".join(
            [
                str(i),
                str(seed(salt, i)),
                *(
                    f"{b}:{name}:{pattern}"
                    for b, name, pattern in jobs(panel, i, chosen)
                ),
            ]
        )


def raw(row, rng, drift_stream):
    n = 8 if rng.next() & 1 else 2
    rates = [rng.uniform() for _ in range(32)]
    draws = Stream(rng.next())
    key = rng.next()

    def sample(size):
        return [sum(1 << j for j in range(size) if draws.uniform() < p) for p in rates]

    a, b, c = sample(n), sample(n), sample(16)
    masks = "".join(f"{x:04x}{y:04x}{z:04x}" for x, y, z in zip(a, b, c, strict=True))
    require(row == ["R", str(n), str(key), masks], "forecast, payments, or seed")
    counts = tuple(x.bit_count() + y.bit_count() for x, y in zip(a, b, strict=True))
    best = max(counts)
    ties = [j for j, k in enumerate(counts) if k == best]
    stream = Stream(key)
    while True:
        slot, tail = divmod(stream.next() * len(ties), 2**64)
        if tail >= 2**64 % len(ties):
            break
    first = ties[slot]
    order = tuple(sorted(range(32), key=lambda j: (-counts[j], j != first, j)))
    menu = initial.Menu(n, counts, order, 0)
    hits = tuple(c[j].bit_count() for j in order)
    stable = tuple(9 * p for p in rates)
    changed = tuple(
        9 * drift_stream.uniform() if drift_stream.next() % 32 == 0 else v
        for v in stable
    )
    return menu, hits, stable, changed


@cache
def cumulative(n, k):
    # Numerators for scores up to and including each threshold.
    mass = [math.comb(k + h, h) * math.comb(n - k + 16 - h, 16 - h) for h in range(17)]
    return tuple(sum(mass[: max(0, s - k + 1)]) for s in range(n + 17))


@cache
def priorities(n, t, u, later):
    # Take differences of expected maxima. The worker uses threshold crossings.
    risk = initial.risks()
    factor = math.comb(n + 17, 16) ** 2
    den = 1
    previous = 0
    cdf = [1] * (n + 17)
    scores = []
    for k, l in zip(later[::2], later[1::2], strict=True):
        den *= factor
        cdf = [
            v * x * y
            for v, x, y in zip(cdf, cumulative(n, k), cumulative(n, l), strict=True)
        ]
        require(cdf[-1] == den, "predictive probability")
        value = sum(
            (s - t) * (cdf[s] - cdf[s - 1])
            for s in range(u + 1, n + 17)
            if risk[n // 2, t, s] <= 500
        )
        diff = value - previous * factor
        allowed = k + 16 > u and risk[n // 2, t, k + 16] <= 500
        require(diff >= 0 and (diff > 0) == allowed, "invalid attainable gain")
        scale = (n + 18) * den
        scores.append(int(allowed) + (18_000_000 * diff + scale) // (2 * scale))
        previous = value
    require(
        all(x >= y for x, y in pairwise(scores)),
        "increasing marginal gain",
    )
    return tuple(scores)


class Visible(NamedTuple):
    n: int
    t: int
    u: int
    later: tuple


def visible(menu, pair, play):
    counts = [menu.counts[j] for j in menu.order[:10]]
    scores = [counts[j] + pair[j] for j in range(2)]
    return Visible(
        2 * menu.n, scores[menu.order[:2].index(play)], max(scores), tuple(counts[2:])
    )


def allocation(rows, budget, name, shape):
    rank = [(0,) * 4] * 8
    if name == "keep":
        plan = [0] * 8
    elif name in ("gain", "room", "stop"):
        if name == "room":
            rank = [
                tuple((k + 16 - m.t) * (SCALE // (m.n + 18)) for k in m.later[::2])
                for m in rows
            ]
        else:
            rank = [priorities(*m) for m in rows]
        # Sorting all marginal gains also checks the worker's greedy placement.
        order = sorted(
            (-x, j, i) for i, scores in enumerate(rank) for j, x in enumerate(scores)
        )
        plan = [0] * 8
        for neg, j, i in order[: budget // 4]:
            if name == "stop" and neg == 0:
                break
            require(plan[i] == j, "unpaid earlier pair")
            plan[i] += 1
    else:
        digits = list(map(int, shape))
        if name == "count":
            order = sorted(range(8), key=lambda i: rows[i].n)
            plan = [digits[order.index(i)] for i in range(8)]
        elif name == "fixed-stop":
            plan = [
                sum(
                    k + 16 > m.u and initial.risks()[m.n // 2, m.t, k + 16] <= 500
                    for k in m.later[: 2 * d : 2]
                )
                for d, m in zip(digits, rows, strict=True)
            ]
        else:
            plan = digits
    require(len(plan) == 8 and all(0 <= i <= 4 for i in plan), "invalid placement")
    if name not in ("fixed-stop", "keep", "stop"):
        require(4 * sum(plan) == budget, "extra budget")
    return tuple(plan), tuple(rank)


def extension(menu, old, reference, paid):
    best = max(
        (
            old.u,
            *[
                menu.counts[j] + h
                for j, h in zip(menu.order[2 : 2 + len(paid)], paid, strict=True)
            ],
        )
    )
    if best <= old.u:
        return reference, Proposal(0, 0, False)
    choices = menu.order[2 : 2 + len(paid)]
    choice = next(
        j for j, h in zip(choices, paid, strict=True) if menu.counts[j] + h == best
    )
    return choice, Proposal(
        (best - old.t) * SCALE // (old.n + 18),
        initial.risks()[menu.n, old.t, best],
        True,
    )


class Decision(NamedTuple):
    actions: tuple
    plan: tuple
    proposals: tuple
    accepted: int
    safe: int
    times: tuple


class Pool(NamedTuple):
    panel: str
    index: int
    menus: tuple
    labels: dict
    zero: tuple
    base: initial.Decision
    arms: dict
    setup: tuple
    draw_ns: int


def controller(line, task, menus, hits, base, rows):
    budget, name, shape = task
    require(
        line[:2] == ["D", f"{budget}:{name}:{shape}"] and len(line) == 20,
        "arm or width",
    )
    base_mask, mask = map(int, line[2:4])
    times = tuple(map(int, line[4:12]))
    require(min(times) >= 0 and times[0] > 0 and times[0] == sum(times[1:]), "clock")
    require(name != "keep" or not any(times[4:7]), "extra work under Keep")
    plan, rank = allocation(rows, *task)
    offers = []
    proposals = []
    selected = []
    for i, (m, field) in enumerate(zip(menus, line[12:], strict=True)):
        parts = list(map(int, field.split(",")))
        require(tuple(parts[:5]) == (plan[i], *rank[i]), "placement or priorities")
        zero, first, play, attempt, action, v, initial_rows, recurrent = parts[5:13]
        require(
            (zero, first, play) == (m.order[0], base.candidates[i], base.actions[i]),
            "incumbent mismatch",
        )
        paid = tuple(parts[13:])
        width = 2 + 2 * plan[i]
        require(
            v == recurrent == 2 * width and initial_rows == 1,
            "visit or prediction count",
        )
        require(paid == hits[i][:width], "unpaid or incorrect observation")
        candidate, item = extension(m, rows[i], play, paid[2:])
        require(attempt == candidate, "incorrect extension")
        proposals.append(candidate)
        offers.append(item)
        selected.append(action)
    accepted = optimize(offers)
    actual = tuple(
        proposals[i] if accepted >> i & 1 else base.actions[i] for i in range(8)
    )
    safe = survival(offers, accepted)
    require(
        (base_mask, mask) == (base.mask, accepted) and safe >= LIMIT, "wrong protection"
    )
    require(tuple(selected) == actual, "wrong final action")
    return Decision(actual, plan, tuple(proposals), accepted, safe, times)


def check_arms(arms):
    for b in BUDGETS:
        for full, short in (("gain", "stop"), ("fixed", "fixed-stop")):
            a, c = arms[b, full], arms[b, short]
            require(
                a.actions == c.actions and a.accepted == c.accepted,
                "changed after stopping",
            )
            require(
                all(x >= y for x, y in zip(a.plan, c.plan, strict=True)),
                "new spending after stopping",
            )
        for name in ("count", "spread", "room", "gain"):
            a, c = arms[b, "fixed"], arms[b, name]
            if a.plan == c.plan:
                require(a[:-1] == c[:-1], "equal plans produced different decisions")


def tables(row, panel):
    tag, phase, risk, gain, *entries = row
    values = initial.risks()
    expected = [values[k] for k in sorted(values) if k[0] in (2, 8)]
    require(
        [tag, phase] == ["T", panel] and list(map(int, entries)) == expected,
        "risk integral",
    )
    require(
        int(risk) > 0 and (int(gain) > 0 if panel in BLIND else int(gain) == 0),
        "table clocks",
    )
    return int(risk), int(gain)


def read(path, panel, salt, chosen, signature=None, count=None):
    require(path.is_file(), f"missing {panel} data")
    if signature is None:
        signature = hashlib.sha256()
    with gzip.open(path, "rt", encoding="ascii") as raw_file:
        lines = csv.reader(raw_file, delimiter="\t")

        def take():
            line = next(lines, None)
            require(line is not None, f"truncated {panel}")
            return line

        def add(fields):
            signature.update(("\t".join(fields) + "\n").encode())

        first = take()
        setup = tables(first, panel)
        add(first[:2] + first[4:])
        for i in range(SIZES[panel] if count is None else count):
            p = take()
            key = seed(salt, i)
            require(p[:-1] == ["P", str(i), str(key)] and int(p[-1]) > 0, "wrong pool")
            add(p[:-1])
            stream, hidden = Stream(key), Stream(drift(key))
            records = [take() for _ in range(8)]
            for record in records:
                add(record)
            menus, hits, stable, future = zip(
                *(raw(r, stream, hidden) for r in records), strict=True
            )
            base = initial.settle(menus, (2,) * 8, [h[:2] for h in hits])
            rows = [
                visible(m, h[:2], act)
                for m, h, act in zip(menus, hits, base.actions, strict=True)
            ]
            arms = {}
            for task in jobs(panel, i, chosen):
                budget, name, code = task
                r = take()
                result = controller(r, task, menus, hits, base, rows)
                arms[budget, code if name == "shape" else name] = result
                add(r[:4] + r[12:])
            if panel in BLIND:
                check_arms(arms)
            yield Pool(
                panel,
                i,
                menus,
                {"stable": stable, "drift": future},
                tuple(m.order[0] for m in menus),
                base,
                arms,
                setup,
                int(p[-1]),
            )
        require(next(lines, None) is None, "extra records")
