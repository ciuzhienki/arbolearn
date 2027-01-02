"""Check case identities and compare both orders at the process level."""

from fractions import Fraction as F
from statistics import median
from typing import NamedTuple

import cases as c


class Trial(NamedTuple):
    shape: str
    output: str
    streams: str
    first: tuple
    warm: tuple
    center: tuple
    edge: tuple
    repeats: int

    def ratio(self):
        return F(self.warm[1], self.warm[0])

    def cold(self):
        return F(self.first[1], self.first[0])

    def control(self, i):
        return F(self.center[i], self.edge[i])


def parse(request, raw, pair):
    lines = raw.decode("ascii").splitlines()
    c.require(
        pair in c.ORDERS and raw.endswith(b"\n") and len(lines) == len(request),
        "worker length",
    )
    jobs = {}
    for cell, line in zip(request, lines, strict=True):
        name, b, seed, reps, pattern = cell
        fields = line.split()
        shape, count = c.profile(name, seed)
        c.require(
            fields[:7] == [*map(str, cell), shape, str(count)], "input or menu mismatch"
        )
        output, rng = fields[7:9]
        c.require(
            all(len(s) == 16 and bytes.fromhex(s).hex() == s for s in (output, rng)),
            "report digest",
        )
        t = list(map(int, fields[9:]))
        c.require(
            len(t) == 2 + 18 * reps and reps % 2 == 0 and min(t) > 0,
            "clock count or duration",
        )
        flip = pair == "ba"
        warm, center, outer = [0, 0], [0, 0], [0, 0]
        for i in range(reps):
            clock = t[2 + 18 * i : 20 + 18 * i]
            x = flip ^ (((pattern >> (i // 2)) ^ i) & 1)
            for j, ns in enumerate(clock[1:5] + clock[14:]):
                warm[x ^ (j in (1, 2, 4, 7))] += ns
            for j in (0, 1):
                a, m, n, z = clock[5 + 5 * j : 9 + 5 * j]
                center[j ^ x] += m + n
                outer[j ^ x] += a + z
        first = t[:2][::-1] if flip else t[:2]
        jobs[name, b] = Trial(
            shape,
            output,
            rng,
            tuple(first),
            tuple(warm),
            tuple(center),
            tuple(outer),
            reps,
        )
    c.require(set(jobs) == set(c.GRID), "wrong case set")
    return jobs


def table(header, rows):
    def show(v):
        return format(float(v), ".10g") if isinstance(v, F) else str(v)

    lines = [header.replace(" ", "\t")]
    for row in rows:
        c.require(len(row) == len(header.split()), "summary length")
        lines.append("\t".join(map(show, row)))
    return ("\n".join(lines) + "\n").encode("ascii")


def classify(case, orders):
    one = F(1)
    lo, hi = F(95, 100), F(105, 100)
    warm = [[r.ratio() for r in group] for group in orders]
    centers = [median(a) for a in warm]
    cold = [median(r.cold() for r in group) for group in orders]
    controls = [[r.control(i) for r in group] for group in orders for i in (0, 1)]
    stable = all(
        lo <= median(g) <= hi and sum(F(4, 5) <= x <= F(5, 4) for x in g) >= 6
        for g in controls
    )
    both = [max(x, y) for x, y in zip(*warm, strict=True)]
    safe = max(centers) <= hi and sum(v <= F(115, 100) for v in both) >= 6
    cold_product = median(a.cold() * b.cold() for a, b in zip(*orders, strict=True))
    start = cold_product <= F(6, 5) ** 2
    visible = stable and safe and start
    wins = sum(v < one for v in both)
    speed = max(centers) <= F(9, 10) and wins >= 7 and sum(v <= lo for v in both) >= 6
    losses = sum(min(x, y) > one for x, y in zip(*warm, strict=True))
    slow = stable and min(centers) > hi and losses >= 6
    changed = c.account(*case, 0, False)[4] > c.account(*case, 0, True)[4]
    gain = visible and changed and speed
    return (
        *case,
        *centers,
        *cold,
        cold_product,
        max(both),
        wins,
        losses,
        int(stable),
        int(safe),
        int(start),
        int(slow),
        int(speed),
        int(gain),
    )


def analyze(keys, payload):
    jobs = c.derive(keys)
    c.require(list(payload) == list(jobs), "process order")
    runs = {j: parse(inputs, payload[j], j[1]) for j, inputs in jobs.items()}
    metrics, work, cases, checks = [], [], [], []
    for case in c.GRID:
        for panel in c.PANELS:
            a, b = (runs[panel, order][case] for order in c.ORDERS)
            c.require(
                a[:3] == b[:3], "output, RNG or geometry changed across processes"
            )
            seed = jobs[panel, "ab"][0][2]
            reference = {"sp": "sr", "sl": "su"}.get(case[0])
            if reference:
                c.require(
                    a[:3] == runs[panel, "ab"][reference, case[1]][:3], "padded replay"
                )
            checks.append((*case, panel, a.shape, a.output, a.streams))
            for order, r in zip(c.ORDERS, (a, b), strict=True):
                metrics.append(
                    (
                        *case,
                        panel,
                        order,
                        *r.first,
                        *r.warm,
                        r.cold(),
                        r.ratio(),
                        r.control(0),
                        r.control(1),
                    )
                )
            for role in ("a", "b"):
                cost = c.account(*case, seed, role == "b")
                calls = 1 + 9 * a.repeats
                # One final batch and one scalar replay per lane follow each set of clocks.
                charged = (calls + 1) * cost[-1] + cost[0] * case[1]
                work.append((*case, panel, role, *cost, calls, charged))
        orders = [[runs[p, arm][case] for p in c.PANELS] for arm in c.ORDERS]
        cases.append(classify(case, orders))
    stable = sum(r[-6] for r in cases)
    safe = sum(r[-5] for r in cases)
    cold = sum(r[-4] for r in cases)
    slow = sum(r[-3] for r in cases)
    gains = {r[:2] for r in cases if r[-1]}
    repeat = all(("sr", b) in gains for b in (2, 32))
    independent = any(n in ("su", "s1", "sp", "sl") for n, b in gains)
    advance = stable == safe == cold == len(cases) and repeat and independent
    visits = [sum(r[-1] for r in work if r[3] == role) * 2 for role in ("a", "b")]
    outcome = (
        len(cases),
        stable,
        safe,
        cold,
        slow,
        len(gains),
        int(repeat),
        int(independent),
        int(advance),
        *visits,
    )
    return {
        "cases.tsv": table(
            "menu budget ab ba cold_ab cold_ba cold_product worst joint_wins joint_losses stable safe first_ok slow speed qualified",
            cases,
        ),
        "process.tsv": table(
            "menu budget panel order first_a_ns first_b_ns warm_a_ns warm_b_ns first_ratio warm_ratio sham_a sham_b",
            metrics,
        ),
        "work.tsv": table(
            "menu budget panel role roots states width checked_slots vectors excluded_ids starts index index_rows prior_plane solved visits calls all_visits_per_process",
            work,
        ),
        "checks.tsv": table("menu budget panel geometry output streams", checks),
        "decision.tsv": table(
            "cases stable safe first_ok slow qualified repeated other advance all_visits_a all_visits_b",
            [outcome],
        ),
    }
