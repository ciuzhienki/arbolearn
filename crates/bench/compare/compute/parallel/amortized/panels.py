"""Panel commitments, exact grid selection, and checks on a deterministic transcript."""

import hashlib
import random
from fractions import Fraction as F
from pathlib import Path

from check import METHODS, Row, audit, require, trace, training
from prices import UNIT, Plan

HERE = Path(__file__).resolve().parent
SPLITS = ("fit", "develop", "transfer")
RULES = METHODS[2:5]
OLD = {"F0": 28, "P0": 31}


def name(code):
    if code >= 28:
        return "F0" if code < 31 else "P0"
    return METHODS[code // 3]


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def source():
    names = ["protocol.md", "commitment.sha256"]
    names.extend(p.name for p in HERE.iterdir() if p.suffix in (".rs", ".py"))
    return "".join(
        f"{digest((HERE / name).read_bytes())}  {name}\n" for name in sorted(names)
    )


def reveal(keys, split):
    """Read only the single panel explicitly authorized by the preceding gate."""
    lines = (HERE / "commitment.sha256").read_text().splitlines()
    require(len(lines) == 3 and len({line[:64] for line in lines}) == 3, "commitments")
    key = bytes.fromhex((keys / f"{split}.seed").read_text())
    require(
        len(key) == 32 and lines[SPLITS.index(split)] == f"{digest(key)}  {split}.seed",
        "reveal",
    )
    return key


def stream(key, index, name):
    return random.Random(int(digest(key + bytes([index]) + name.encode("ascii")), 16))


def inputs(key, split):
    mode = split == "transfer"
    out = []
    for index in range(24 if split == "fit" else 16):
        jobs = stream(key, index, "jobs")
        limit = stream(key, index, "capacity")
        scale = [limit.randrange(1, 4) for _ in range(2)]
        sizes = (10, 12) if mode else (14, 18)
        if split == "fit":
            sizes = (sizes[index % 2],)
        stages = []
        for n in sizes:
            while len(stages) < n:
                row = [(0, (0, 0))]
                for _ in range(2 if mode else 1):
                    row.append(
                        (
                            jobs.randint(1, 100),
                            (jobs.randint(1, 40), jobs.randint(1, 40)),
                        )
                    )
                stages.append(tuple(row))
            cap = tuple(
                scale[j] * sum(max(c[j] for _, c in row) for row in stages) // 4
                for j in range(2)
            )
            out.append(Plan(cap, tuple(stages)))
    return out


def order(key, idx, stage, choices):
    rng = stream(key, idx, "order_" + stage)
    if stage in ("fit", "half"):
        start = 22 if stage == "fit" else 25
        codes = list(range(start, start + 3))
        rng.shuffle(codes)
        return [(code, 0) for code in codes]
    jobs = []
    for _ in range(3):
        codes = list(range(22))
        if stage == "transfer":
            for rule, code in OLD.items():
                if rule in choices:
                    codes.extend(range(code, code + 3))
        rng.shuffle(codes)
        jobs.extend((code, choices.get(name(code), 0)) for code in codes)
    return jobs


def request(plans, jobs):
    lines = []
    for i, (plan, commands) in enumerate(zip(plans, jobs, strict=True)):
        fields = [i, len(plan.stages), len(plan.stages[0]) - 1, *plan.capacity]
        for row in plan.stages:
            for gain, cost in row[1:]:
                fields.extend((gain, *cost))
        for pair in commands:
            fields.extend(pair)
        lines.append(" ".join(map(str, fields)) + "\n")
    return "".join(lines).encode()


def decode(payload, jobs):
    data = iter(payload.splitlines())
    clocks = []
    results = []
    for i, commands in enumerate(jobs):
        group = {}
        times = {}
        for code, k in commands:
            line = next(data, b"")
            fields = list(map(int, line.split()))
            require(
                fields[:3] == [i, code, k] and len(fields) >= 4 and fields[3] > 0,
                "order or time",
            )
            values = fields[4:]
            require(
                len(values) == (730 if 22 <= code < 28 else len(Row._fields)),
                "record length",
            )
            require(group.setdefault(code, values) == values, "repeated results")
            times.setdefault(code, []).append(fields[3])
        clocks.append(times)
        results.append(group)
    require(next(data, None) is None, "trailing data")
    return results, clocks


def select(plans, roots, half=None):
    """Keep exact sums. The instance count is common to every candidate."""
    scales = [
        max(1, UNIT * sum(max(x for x, _ in row) for row in p.stages)) for p in plans
    ]
    decisions = {}
    details = {}
    for j, name in enumerate(RULES):
        cost = []
        for k in range(729):
            loss = sum(
                F(r[22 + j][k + 1], scale)
                for r, scale in zip(roots, scales, strict=True)
            )
            prune = (
                0
                if half is None
                else sum(F(r[25 + j][k + 1], max(1, r[25 + j][0])) for r in half)
            )
            cost.append((-prune, loss, k))
        cut, loss, k = min(cost)
        decisions[name] = k
        ties = sum(a == cut if half is not None else b == loss for a, b, _ in cost)
        details[name] = {
            "index": k,
            "loss": str(loss / len(plans)),
            "cut": str(-cut / len(plans)),
            "objective_ties": ties,
            "final_ties": sum(a == cut and b == loss for a, b, _ in cost),
        }
    return decisions, details


def verify(plans, rows, stage, choices):
    for plan, seen in zip(plans, rows, strict=True):
        if stage in ("fit", "half"):
            base = 22 if stage == "fit" else 25
            for j, method in enumerate(RULES):
                require(
                    training(plan, method, base == 25) == seen[base + j], "price grid"
                )
        else:
            expected = audit(plan, choices)
            for i, record in enumerate(expected):
                require(record == tuple(seen[i]), f"independent search {i}")
            for old, code in OLD.items():
                if old in choices:
                    for i, record in enumerate(trace(plan, old[0], choices[old])):
                        require(record == tuple(seen[code + i]), "prior fit control")
                        require(
                            expected[i].gain
                            <= record.gain
                            <= expected[21].gain
                            <= record.upper
                            <= expected[i].upper,
                            "prior fit certificate",
                        )
                        if i == 2:
                            require(
                                record.path == expected[21].path,
                                "prior fit canonical plan",
                            )


def gate(rows, phase, previous=None, retained=()):
    """Use exact arithmetic on paired full traversals. The two sizes share a seed."""
    require(len(rows) == 32, "screen sample")
    require(phase in ("develop", "revisit", "transfer"), "screen phase")
    require(
        (phase == "revisit") == (previous is not None), "prior development required"
    )
    require(not retained or phase == "transfer", "misplaced controls")
    g = METHODS.index("G") * 3 + 2
    means = {}
    totals = {}
    refs = {
        rule: (rows, METHODS.index(rule) * 3 + 2) for rule in ("Zero", "H", "F", "P")
    }
    for rule, code in OLD.items():
        required = rule in retained
        require(
            all((code + i in r) == required for r in rows for i in range(3)),
            "retained controls",
        )
        if required:
            refs[rule] = (rows, code + 2)
    if previous is not None:
        for rule in RULES:
            refs[rule + "0"] = (previous, METHODS.index(rule) * 3 + 2)
    for rule, (controls, j) in refs.items():
        effects = [1 - F(r[g][7], c[j][7]) for r, c in zip(rows, controls, strict=True)]
        means[rule] = sum(effects) / 32
        totals[rule] = F(sum(r[g][7] for r in rows), sum(c[j][7] for c in controls))
        if rule == "Zero":
            passes = means[rule] >= F(1, 10) and all(
                sum(group) > 0
                for group in (effects[::2], effects[1::2], effects[:16], effects[16:])
            )
    p = METHODS.index("P") * 3 + 2

    def delta(modify):
        return (
            sum(
                F(modify(r[g][3], r[2][3]) - modify(r[p][3], r[2][3]), r[2][3])
                for r in rows
            )
            / 32
        )

    raw = delta(lambda x, _: x)
    added = all(
        s >= F(1, 20) if name in ("P", "P0") else s > 0
        for name, s in means.items()
        if name not in ("Zero", "G0")
    )
    improved = phase != "revisit" or means["G0"] > 0
    engineering = all(size < 1 for rule, size in totals.items() if rule in ("P", "P0"))
    return {
        "savings": {r: str(v) for r, v in means.items()},
        "total_ratios": {r: str(v) for r, v in totals.items()},
        "root_change": str(raw),
        "capped_change": str(delta(min)),
        "rounded_change": str(delta(lambda x, u: min(x, u) // UNIT * UNIT)),
        "mechanism": passes,
        "added": added,
        "engineering": engineering,
        "improved": improved,
        "pass": passes and added and improved and engineering,
        "revise": phase == "develop" and passes and means["P"] < F(1, 20) and raw < 0,
    }
