"""Replay every fit, paid prefix, decision, and development choice."""

import csv
import gzip
import json
import statistics
from typing import NamedTuple

import allocation as a
import study
from oracle import Stream
from plan import digest, require, sources
from selection import prior

COUNTS = {"dev": 192, "validation": 192, "blind-a": 2112, "blind-b": 2112}
BLIND = ("blind-a", "blind-b")
HERE = a.HERE
mean = statistics.fmean


def jobs(salts, panel):
    for i in range(COUNTS[panel]):
        yield panel, i, int(digest(f"precision:{salts[panel]}:{i}".encode())[:16], 16)


def registration(salts):
    require(set(salts) == set(COUNTS) and len(set(salts.values())) == 4, "salts")
    for s in salts.values():
        require(len(s) == 64 and bytes.fromhex(s).hex() == s, "salt format")
    known = set(range(10_000, 10_064))
    floor = prior.prior
    previous = prior.samples.panels.previous
    for module in (
        floor.plan,
        floor.run,
        floor,
        previous,
        prior.before,
        prior.design,
        prior,
        study,
    ):
        old = json.loads((module.HERE / "seeds.json").read_text())
        if module is study:
            require(
                module.registration(old)
                == json.loads((module.HERE / "registration.json").read_text()),
                "changed planner",
            )
        if module in (floor, previous):
            items = module.jobs(old)
        elif module is prior.before:
            items = (
                job
                for p in old
                for job in module.tasks(old, p, "1" if p.startswith("blind") else "-")
            )
        else:
            items = (job for p in old for job in module.jobs(old, p))
        known.update(x[2] for x in items)
    for p in COUNTS:
        for _, _, seed in jobs(salts, p):
            require(seed not in known, "overlap")
            known.add(seed)
    return {
        "reviewed_implementation_sha256": "9fe2500d906797a6a77f86052a47af55cb48e51da90b7d7c75e3b0a0afa58f66",
        "reviewed_draft_sha256": "06331cc9aa4bf91023ae36f21fe21b63fe27edcbe357e3752f4e9db1c5a3b828",
        "protocol": digest((HERE / "protocol.md").read_bytes()),
        "seed_sha256": {p: digest(s.encode()) for p, s in salts.items()},
        "sources": sources(
            [
                study.HERE / "registration.json",
                study.HERE / "seeds.json",
                *(
                    HERE / name
                    for name in (
                        "build.py",
                        "main.rs",
                        "allocation.py",
                        "power.py",
                        "power.txt",
                        "verify.py",
                        "review.py",
                        "test_precision.py",
                    )
                ),
            ]
        ),
    }


class Pool(NamedTuple):
    panel: str
    index: int
    rows: tuple
    labels: tuple
    fit: int
    samples: int
    table: int
    arms: dict


def menu(row, rng, blind):
    tag, tier, key, score, x, y, z = row
    n = (2 if blind else 4) * (4 if rng.next() & 1 else 1)
    p = [rng.uniform() for _ in range(32)]
    draw = Stream(rng.next())
    seed = rng.next()
    require(tag == "R" and (int(tier), int(key)) == (n, seed), "forecast count or seed")
    q, r, h = (
        tuple(sum(draw.uniform() < v for _ in range(k)) for v in p) for k in (n, n, 16)
    )
    counts = tuple(m + k for m, k in zip(q, r, strict=True))
    require(
        tuple(tuple(map(int, f.split(","))) for f in (x, y, z)) == (counts, q, h), "fit"
    )
    peak = max(counts)
    tied = [i for i, c in enumerate(counts) if c == peak]
    stream = Stream(seed)
    while True:
        j, rest = divmod(stream.next() * len(tied), 2**64)
        if rest >= 2**64 % len(tied):
            break
    m = a.menu(n, counts, tied[j])
    require(int(score) == m.score, "bound score")
    return m, tuple(9 * v for v in p), h


def decision(row, name, widths, menus, all_hits, signature):
    tag, method, ns, assign, guard, mask, *cells = row
    times = tuple(map(int, (ns, assign, guard)))
    require(
        (tag, method) == ("D", name)
        and times[0] > 0
        and min(times) >= 0
        and times[0] >= sum(times[1:]),
        "decision batch",
    )
    require(name != "zero" or times[2] == 0, "unexpected guard")
    paid = []
    proposals = []
    final = []
    for cell, m, k, raw in zip(cells, menus, widths, all_hits, strict=True):
        zero, candidate, action, v, i, r, *h = map(int, cell.split(","))
        require(zero == m.order[0] and v == r == 2 * k and i == 1, "fallback or budget")
        require(h == [raw[j] for j in m.order[:k]], "paid prefix")
        paid.append(h)
        proposals.append(candidate)
        final.append(action)
    result = a.settle(menus, widths, paid, times)
    require(
        (tuple(proposals), tuple(final), int(mask))
        == (result.candidates, result.actions, result.mask),
        "guard or action",
    )
    signature.update(("\t".join([name, mask, *cells]) + "\n").encode())
    return result, paid


def order(index, size):
    offsets = (
        [0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6]
        if size == 12
        else [0, 1, 7, 2, 6, 3, 5, 4]
    )
    return tuple(a.METHODS[(index + k) % size] for k in offsets)


def read(path, tasks, target, signature):
    require(path.is_file(), f"missing panel at {path}")
    with gzip.open(path, "rt", encoding="ascii") as stream:
        lines = csv.reader(stream, delimiter="\t")

        def pull():
            row = next(lines, None)
            require(row is not None, f"truncated panel at {path}")
            return row

        tag, t, *values = pull()
        table = a.risks()
        require(
            tag == "T"
            and int(t) > 0
            and list(map(int, values)) == [table[k] for k in sorted(table)],
            "risk table",
        )
        for panel, index, seed in tasks:
            p, key, i, s, fit, draws = pull()
            require((p, key, int(i), int(s)) == ("P", panel, index, seed), "pool id")
            signature.update(f"{panel}\t{i}\t{s}\t{draws}\n".encode())
            rng = Stream(seed)
            blind = panel in BLIND
            menus, truth, all_hits = zip(
                *(menu(pull(), rng, blind) for _ in range(8)), strict=True
            )
            require(
                int(fit) > 0 and int(draws) == sum(32 * (16 + 2 * m.n) for m in menus),
                "sampling costs",
            )
            plans = a.placements(menus, seed, target)
            decisions = {}
            for name in order(index, 12 if blind else 8):
                arm, paid = decision(
                    pull(), name, plans[name], menus, all_hits, signature
                )
                decisions[name] = arm
                if name == "score" and not blind:
                    for pct in a.RATES:
                        widths = a.prefix(menus, pct)
                        require(
                            all(k <= len(h) for k, h in zip(widths, paid, strict=True)),
                            "unpaid observation",
                        )
                        decisions[pct] = a.settle(menus, widths, paid)
            yield Pool(
                panel,
                index,
                menus,
                truth,
                int(fit),
                int(draws),
                int(t) if not index else 0,
                decisions,
            )
        require(next(lines, None) is None, "trailing data")


def regret(group, method):
    return mean(
        max(q) - q[i]
        for p in group
        for q, i in zip(p.labels, p.arms[method].actions, strict=True)
    )


def select(data):
    names = (*a.FIXED, *a.LOW, *a.RATES)

    def rank(name, panel):
        group = data[panel]
        return (regret(group, name), mean(2 * sum(p.arms[name].widths) for p in group))

    dev, val = ({k: rank(k, p) for k in names} for p in a.SOURCES)
    first = sorted(a.FIXED, key=lambda k: (dev[k][0], k))[:2]
    fixed = min(first, key=lambda k: (val[k][0], k))
    low = min(a.LOW, key=lambda k: (val[k][0], dev[k][0], k))
    choices = [k for k in a.RATES if dev[k][1] <= 16]
    finalists = set(sorted(choices, key=lambda k: (dev[k], k))[:3]) | {0}
    target = min((k for k in finalists if val[k][1] <= 16), key=lambda k: (val[k], k))
    advanced = (*first, *a.LOW, *finalists)
    chosen = fixed, low, target
    rows = [[k, *dev[k], *val[k], int(k in advanced), int(k in chosen)] for k in names]
    return chosen, prior.render(
        "rule dev_regret dev_visits val_regret val_visits finalist selected", rows
    )
