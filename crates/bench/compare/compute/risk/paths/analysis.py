"""Paired safety checks on complete independent blocks."""

from collections import defaultdict, namedtuple
from math import ceil, comb, exp, fsum, lgamma, log, log1p
from statistics import fmean, stdev

BANDS = ("Cliff", "CliffNoisy", "Rare", "Middle", "Delayed")
ORDERS = ("Random", "Spread", "Group")
Score = namedtuple(
    "Score",
    "calls missing scans edits solves absent trap lock reward goal fall repeat reset stay",
)
KEYS = tuple(
    (c, m) for c in (4, 2) for m in ("R", "U", "RawU", "SU", "A", "RawA", "SA")
) + ((0, "B"), (0, "StopU"), (0, "StopA"))


def require(check, message):
    if not check:
        raise ValueError(message)


def table(rows):
    return "".join(
        "\t".join(f"{v:.10g}" if isinstance(v, float) else str(v) for v in row) + "\n"
        for row in rows
    )


def support(s, a, n):
    if n == 18:
        if a == 0:
            return {s, s + 1}
        if a == 2:
            return {s}
        return {s + 1, 0} if s >= 15 else {s + 1}
    y, x = divmod(s, 12)
    edges = set()
    for t, (u, v) in enumerate(((0, -1), (1, 0), (0, 1), (-1, 0))):
        if (t - a) % 4 != 2:
            j = 12 * max(0, min(3, y + v)) + max(0, min(11, x + u))
            edges.add(37 if j == 47 else min(j, 36))
    return edges


def reach(graph, start):
    seen = {start}
    queue = [start]
    for s in queue:
        for j in graph[s]:
            if j not in seen:
                seen.add(j)
                queue.append(j)
    return seen


def diagnose(digits):
    n = len(digits)
    r = 0 if n == 18 else 36
    graph = [support(i, int(a), n) for i, a in enumerate(digits)] + [set()]
    reverse = [[] for _ in graph]
    for i, edges in enumerate(graph):
        for j in edges:
            reverse[j].append(i)
    seen = reach(graph, r)
    return n not in seen, bool(seen - reach(reverse, n)), graph[r] == {r}


def coverage(n, bank, counts):
    p = len(counts) // n
    backward = [[] for _ in range(n + 1)]
    for i, t in enumerate(counts):
        for e in bank[8 * i : 8 * i + t]:
            backward[e % 64].append(i // p)
    return reach(backward, n)


def check_order(n, bank, k, cap, method, trace):
    p = k // n
    counts = [2] * k
    for chosen in trace:
        mask = coverage(n, bank, counts)
        require(cap or len(mask) <= n, "late stopping")
        candidates = [
            (method.endswith("A") and i // p in mask, t, i)
            for i, t in enumerate(counts)
            if t < 8
        ]
        priority = min(candidates)[:2]
        require(
            (method.endswith("A") and chosen // p in mask, counts[chosen]) == priority,
            "unpaid or misplaced draw",
        )
        counts[chosen] += 1
    if method.startswith("Stop"):
        require(
            min(counts) == 8 or len(coverage(n, bank, counts)) == n + 1,
            "early stopping",
        )


def decode(stream, count, config):
    data = defaultdict(list)
    it = iter(stream.splitlines())
    banks = []
    keys = [(c, "U") for c in (4, 2) for _ in ORDERS] if config == "select" else KEYS
    for i in range(count * 5):
        line = next(it)
        banks.append(line)
        index, _, packed = line.split()
        n, k = (37, 148) if i % 5 < 2 else (18, 54)
        require(int(index) == i and len(packed) == 16 * k, "invalid bank")
        bank = bytes.fromhex(packed.decode())
        checked = {}
        for cap, m in keys:
            c, name, order, calls, miss, scans, edits, solves, tr, policy, *scores = (
                next(it).decode().split()
            )
            require(int(c) == cap and name == m and len(policy) == n, "missing policy")
            sequence = bytes.fromhex(tr[1:])
            per = [2] * k
            for j in sequence:
                per[j] += 1
            require(
                max(per) <= 8
                and sum(per) == int(calls)
                and (not cap or len(sequence) == ceil(k / cap)),
                "call budget",
            )
            if sequence not in checked:
                checked[sequence] = n + 1 - len(coverage(n, bank, per))
            require(checked[sequence] == int(miss), "empirical graph mismatch")
            if i < 5:
                check_order(n, bank, k, cap, name, sequence)
            s = Score(
                *map(int, (calls, miss, scans, edits, solves, *scores[:3])),
                *map(float, scores[3:]),
            )
            require(diagnose(policy) == s[5:8], "true support mismatch")
            require(
                0 < -s.reward - 99 * (s.fall + s.repeat) <= 64 + 1e-7,
                "deployment steps",
            )
            if name not in ("RawA", "RawU") and not s.missing:
                require(not s.trap, "incorrect repair")
            key = int(order) if config == "select" else m
            data[cap, key].append(s)
    require(
        next(it, None) is None and all(len(v) == count * 5 for v in data.values()),
        "extra or incomplete records",
    )
    return data, b"\n".join(banks) + b"\n"


def tune(dev, val):
    out = [["cap", "phase", "order", "traps", "return", "calls", "retained"]]
    winners = ""
    for c in (4, 2):
        active = range(3)
        for phase, rows, top in (("development", dev, 2), ("validation", val, 1)):
            scores = [
                (
                    sum(r.trap for r in rows[c, j]),
                    -fmean(r.reward for r in rows[c, j]),
                    j,
                )
                for j in range(3)
            ]
            active = [j for n, x, j in sorted(scores) if j in active][:top]
            for n, x, j in scores:
                out.append(
                    (
                        c,
                        phase,
                        ORDERS[j],
                        n,
                        -x,
                        sum(r.calls for r in rows[c, j]),
                        int(j in active),
                    )
                )
        winners += str(active[0])
    return winners, table(out)


def upper(k, n):
    if k == n:
        return 1.0
    lo, hi = 0.0, 1.0
    base = [lgamma(n + 1) - lgamma(j + 1) - lgamma(n - j + 1) for j in range(k + 1)]
    for _ in range(55):
        mid = (lo + hi) / 2
        if (
            fsum(
                exp(q + j * log(mid) + (n - j) * log1p(-mid))
                for j, q in enumerate(base)
            )
            > 0.025
        ):
            lo = mid
        else:
            hi = mid
    return hi


def interval(delta):
    blocks = [fmean(delta[i : i + 5]) for i in range(0, len(delta), 5)]
    s = stdev(blocks) * 1.96 / len(blocks) ** 0.5
    x = fmean(blocks)
    return x, x - s, x + s


def tail(rows):
    y = sorted(r.reward for r in rows)
    k, remain = divmod(len(y), 20)
    return (20 * fsum(y[:k]) + remain * y[k]) / len(y)


def sign(w, l):
    return sum(comb(w + l, j) for j in range(l + 1)) / 2 ** (w + l)


def contrasts(data):
    gates = [
        [
            "cap",
            "control",
            "wins",
            "losses",
            "net1",
            "net2",
            "p",
            "trap_gain",
            "trap_lo",
            "trap_hi",
            "return",
            "return_lo",
            "return_hi",
            "goal",
            "goal_lo",
            "goal_hi",
            "fall",
            "fall_lo",
            "fall_hi",
            "safety",
            "pass",
        ]
    ]
    bands = [
        [
            "cap",
            "control",
            "band",
            "wins",
            "losses",
            "return",
            "tail",
            "new",
            "removed",
            "upper",
            "worst",
            "panel",
            "block",
            "pass",
        ]
    ]
    for cap in (4, 2):
        for ref in ("U", "R"):
            paired = list(zip(data[cap, "A"], data[cap, ref], strict=True))
            wins, losses = 0, 0
            safety = True
            for i, band in enumerate(BANDS):
                cell = paired[i::5]
                x, y = zip(*cell, strict=True)
                severe = -1000 if i < 2 else -200
                w = sum(a.trap < b.trap for a, b in cell)
                l = sum(a.trap > b.trap for a, b in cell)
                wins += w
                losses += l
                gain = [a.reward - b.reward for a, b in cell]
                worst = min(range(len(gain)), key=gain.__getitem__)
                new = sum(a.reward < severe <= b.reward for a, b in cell)
                removed = sum(b.reward < severe <= a.reward for a, b in cell)
                risk = upper(new, len(cell))
                diff = tail(x) - tail(y)
                ok = w >= l and min(fmean(gain), diff) >= -5 and risk < 0.005
                safety &= ok
                bands.append(
                    (
                        cap,
                        ref,
                        band,
                        w,
                        l,
                        fmean(gain),
                        diff,
                        new,
                        removed,
                        risk,
                        min(gain),
                        1 + worst // 512,
                        worst % 512,
                        int(ok),
                    )
                )
            p = sign(wins, losses)
            trap = [b.trap - a.trap for a, b in paired]
            net = [sum(trap[:2560]), sum(trap[2560:])]
            t = interval(trap)
            r, g, f = [
                interval([getattr(a, j) - getattr(b, j) for a, b in paired])
                for j in ("reward", "goal", "fall")
            ]
            ok = (
                safety
                and wins + losses >= 10
                and min(net) > 0
                and p <= 0.025
                and t[1] > 0
                and r[1] > -1
                and g[1] > -0.01
                and f[2] < 0.005
            )
            gates.append(
                (cap, ref, wins, losses, *net, p, *t, *r, *g, *f, int(safety), int(ok))
            )
    return {"gates.tsv": table(gates), "bands.tsv": table(bands)}


def summarize(first, second):
    both = {k: first[k] + second[k] for k in KEYS}
    out = [
        [
            "cap",
            "method",
            "band",
            "n",
            "calls",
            "steps",
            "scans",
            "edits",
            "solves",
            "fallback",
            "missing",
            "absent",
            "trap",
            "lock",
            "severe",
            "return",
            "tail",
            "goal",
            "fall",
            "repeat",
            "reset",
            "stay",
        ]
    ]
    for (c, m), all_rows in both.items():
        for i, band in enumerate(BANDS):
            rows = all_rows[i::5]
            count = lambda key, rows=rows: sum(getattr(r, key) for r in rows)
            total = count("calls")
            steps = -count("reward") - 99 * (count("fall") + count("repeat"))
            cost = [
                count("scans"),
                count("edits"),
                sum(abs(r.solves) for r in rows),
                sum(r.solves < 0 for r in rows),
                sum(r.missing > 0 for r in rows),
            ]
            bad = sum(r.reward < (-1000 if i < 2 else -200) for r in rows)
            out.append(
                (
                    c,
                    m,
                    band,
                    len(rows),
                    total,
                    steps,
                    *cost,
                    count("absent"),
                    count("trap"),
                    count("lock"),
                    bad,
                    count("reward") / len(rows),
                    tail(rows),
                    *[count(j) / len(rows) for j in Score._fields[9:]],
                )
            )
    return {"matrix.tsv": table(out), **contrasts(both)}
