"""Account for every prefix and independently check local probes."""

from collections import defaultdict

import prepare
from analysis import Score, coverage, diagnose, reach, require

LABELS = (
    "U",
    "Ua",
    "F",
    "Fa",
    "A",
    "Aa",
    "O",
    "Oa",
    "Menu",
    "Anchor",
    "Check",
    "Both",
    "Raw",
    "Wide",
)
BILL = [
    "phase",
    "cap",
    "schedule",
    "tasks",
    "calls",
    "extra",
    "provisional",
    "graph",
    "local",
    "probes",
    "readouts",
    "repair_scans",
    "edits",
]
SCHEDULE = {
    "Ua": "U",
    "Fa": "F",
    "Aa": "A",
    "Oa": "O",
    "Anchor": "Menu",
    "Both": "Check",
    "Raw": "Check",
}


def marked(policy, bank):
    n = len(policy)
    p = 4 if n == 37 else 3
    graph = [set() for _ in range(n + 1)]
    reverse = [set() for _ in graph]
    warning = set()
    for i in range(n * p):
        s, a = divmod(i, p)
        for e in bank[8 * i : 8 * i + 2]:
            if e >= 64:
                warning.add(s)
            if int(policy[s]) == a:
                graph[s].add(e % 64)
                reverse[e % 64].add(s)
    live = reach(graph, 36 if n == 37 else 0)
    return (live - reach(reverse, n)) | (live & warning)


def probes(bank, n, trace, eligible):
    p = 4 if n == 37 else 3
    counts = [2] * (p * n)
    active = 0
    options = set()

    def update(s):
        cells = range(s * p, s * p + p)
        options.difference_update(cells)
        alerts = set()
        exit_seen = False
        for k in cells:
            outcomes = bank[8 * k : 8 * k + counts[k]]
            if max(outcomes) >= 64:
                alerts.add(k)
            elif any(x != s for x in outcomes):
                exit_seen = True
        if alerts and not exit_seen:
            options.update(j for j in cells if j not in alerts and counts[j] < 8)

    for s in eligible:
        update(s)
    for choice in trace:
        if options:
            require(
                choice in options and counts[choice] == min(counts[j] for j in options),
                "probe priority",
            )
            active += 1
        counts[choice] += 1
        if choice // p in eligible:
            update(choice // p)
    return active


def decode(text, phase, nblocks):
    selection = phase in prepare.SELECT
    width = 5 if selection else 6
    stream = iter(text.splitlines())
    banks = []
    data = defaultdict(list)
    costs = defaultdict(lambda: [0] * 10)
    keys = [(c, m) for c in (4, 2) for m in LABELS]
    if selection:
        keys = [(c, m) for c in (4, 2) for _ in range(9) for m in ("F", "Fa")]
    else:
        keys.insert(0, (0, "B"))
    for i in range(nblocks * width):
        line = next(stream)
        banks.append(line)
        idx, level, raw = line.split()
        n, k = (37, 148) if i % width < 2 else (18, 54)
        bank = bytes.fromhex(raw.decode())
        require(
            int(idx) == i
            and len(bank) == 8 * k
            and (float(level) < 0) == (i % width == 5),
            "invalid bank",
        )
        if n == 18:
            risky = {0, 16, 17} if float(level) < 0 else {15, 16, 17}
            for j, v in enumerate(bank):
                if v >= 64:
                    require(
                        v == 64 and j // 8 % 3 == 1 and j // 24 in risky,
                        "misattributed fall",
                    )
        checked = {}
        traces = {}
        seen = set()
        for cap, m in keys:
            (
                init,
                graph,
                local,
                query,
                c,
                label,
                order,
                calls,
                miss,
                scans,
                edits,
                zero,
                t,
                policy,
                *values,
            ) = next(stream).decode().split()
            key = cap, (m + order if selection else m)
            require(
                (cap, m) == (int(c), label)
                and zero == "0"
                and len(policy) == n
                and key not in seen,
                "policy index",
            )
            seen.add(key)
            trace = bytes.fromhex(t[1:])
            per = [2] * k
            for chosen in trace:
                per[chosen] += 1
            require(
                max(per) <= 8
                and sum(per) == int(calls)
                and len(trace) == ((k + cap - 1) // cap if cap else 0),
                "budget",
            )
            if trace not in checked:
                checked[trace] = n + 1 - len(coverage(n, bank, per))
            require(checked[trace] == int(miss), "paid coverage")
            s = Score(
                *map(int, (calls, miss, scans, edits, zero, *values[:3])),
                *map(float, values[3:]),
            )
            truth = (
                diagnose(policy)
                if n == 37
                else ("2" in policy, "2" in policy, policy[0] == "2")
            )
            require(
                truth == s[5:8] and (m == "Raw" or s.missing or not s.trap), "support"
            )
            require(
                0 < -s.reward - 99 * (s.fall + s.repeat) <= 64 + 1e-7, "deployment cost"
            )
            data[key].append(s)
            tag = SCHEDULE.get(m, m)
            tag = tag + order if selection else tag
            credit = [0] * 10
            require(
                int(local) == (len(trace) if tag in ("Check", "Wide") else 0),
                "check count",
            )
            if m not in SCHEDULE:
                traces[cap, tag] = trace
                credit[:7] = [
                    1,
                    s.calls,
                    len(trace),
                    *map(int, (init, graph, local, query)),
                ]
                if not selection:
                    if m == "B":
                        eligible = marked(policy, bank)
                    if m in ("Check", "Wide"):
                        allowed = eligible if m == "Check" else range(n)
                        require(
                            probes(bank, n, trace, allowed) == int(query),
                            "probe ledger",
                        )
            else:
                require(traces[cap, tag] == trace, "unequal evidence")
            if m != "Raw":
                credit[7:] = [1, s.scans, s.edits]
            bill = costs[phase, cap, tag]
            for j, num in enumerate(credit):
                bill[j] += num
    require(
        next(stream, None) is None
        and all(len(v) == nblocks * width for v in data.values()),
        "incomplete",
    )
    return data, b"\n".join(banks) + b"\n", [(*k, *v) for k, v in sorted(costs.items())]
