"""Reconstruct the fitted continuous models, all labels, search bills, and deployment costs."""

import gzip
import math
import struct
import sys
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
sys.path.insert(1, str(HERE.parent / "controls"))

import panels
from panels import oracle
from plan import require

WIDTH = {**panels.WIDTH, "linear": 32}
DRAWS = {**panels.DRAWS, "linear": 48}
STATES = {"lake8": 64, "stock": 24, "dispatch": 153}
LIMIT = {**panels.SEVERE, "linear": 0.05}
PARTS = {
    "Pool": [(5, 5)],
    "Short": [(5, 6)],
    "Mean": [(0, 1), (2, 2)],
    "q": [(0, 1)],
    "r": [(2, 2)],
    "Pair": [(3, 3), (4, 4)],
    "Triple": [(0, 0), (1, 1), (2, 2)],
    "Repeat": [(3, 3)],
}
BLOCKS = [(0, 16), (16, 32), (32, 48), (0, 24), (24, 48), (0, 48)]
BASES = ("Pool", "Short", "Mean")
SEARCH = {f"{k}{b}": (k, b) for k in BASES for b in (32, 128)}
POOL = 8


def jobs(panel, salt, worker):
    for j in range(worker, panels.PANELS[panel], 2):
        for task in WIDTH if panel.startswith("blind") else STATES:
            text = f"pooling-v1:{salt}:{panel}:{task}:{j}"
            yield task, j, int.from_bytes(sha256(text.encode()).digest()[:8], "big")


def ls(data):
    """Eliminate x first, independently of the worker's inverse formula."""
    x, u, y = zip(*data, strict=True)

    def dot(a, b):
        return math.fsum(i * j for i, j in zip(a, b, strict=True))

    xx, uu, xu = dot(x, x), dot(u, u), dot(x, u)
    trace = xx + uu
    ridge = int(xx * uu - xu * xu <= 1e-12 * trace * trace)
    xx += ridge * max(1, trace) * 1e-6
    uu += ridge * max(1, trace) * 1e-6
    b = (dot(u, y) - xu * dot(x, y) / xx) / (uu - xu * xu / xx)
    return (dot(x, y) - xu * b) / xx, b, ridge


def backup(coeff, curve, x, u):
    a, b, _ = coeff
    p, c = curve
    mean = a * x + b * u
    return (
        x * x + 0.2 * u * u + 0.45 * sum(p * (mean + w) ** 2 + c for w in (-0.2, 0.2))
    )


def solve(coeff):
    curve = (1.0, 0.0)
    for _ in range(5):
        c = backup(coeff, curve, 0, 0)
        curve = (min(backup(coeff, curve, 1, -j / 4) for j in range(8)) - c, c)
    return curve


def linear(seed):
    rng = oracle.Stream(seed)
    truth = (0.7 + 0.4 * rng.uniform(), 0.5 + 0.6 * rng.uniform(), 0)
    xs = [2 * rng.uniform() - 1 for _ in range(8)]
    st = oracle.Stream(rng.next())
    samples = []
    for _ in range(48):
        x, u, z = [2 * st.uniform() - 1 for _ in range(3)]
        samples.append((x, u, truth[0] * x + truth[1] * u + z * math.sqrt(3) * 0.2))
    fits = [ls(samples[i:j]) for i, j in BLOCKS]
    curves = [solve(pair) for pair in fits] + [(1.0, 0.0)]

    def vector(x, model, continuation):
        return [-backup(model, continuation, x, -1 + 2 * i / 31) for i in range(32)]

    refs = [(s, rng.next(), vector(x, truth, solve(truth))) for s, x in enumerate(xs)]
    rows = {}
    for k, pairs in PARTS.items():
        values = []
        for x in xs:
            blocks = [vector(x, fits[i], curves[j]) for i, j in pairs]
            values.append(
                [math.fsum(col) / len(pairs) for col in zip(*blocks, strict=True)]
            )
        rows[k] = values
    return refs, fits, rows


def row(raw, n, target=None):
    a = tuple(map(float, raw.split(",")))
    require(len(a) == n and all(map(math.isfinite, a)), "score row")
    if target is not None:
        require(
            max(abs(v - w) for v, w in zip(a, target, strict=True)) < 1e-9,
            "reference discrepancy",
        )
    return a


def tokens(src, tag, n):
    line = next(src, "").split()
    require(len(line) == n and line[0] == tag, "invalid " + tag + " line")
    return line[1:]


def search(raw, order, n, b):
    action, i, r, mask, first, depth, *counts = map(int, raw.split(","))
    require(len(counts) == n and min(counts) >= 0 and sum(counts) == b, "visits")
    require(
        i == 1 and 1 <= depth <= r <= b and 0 <= action < n and counts[action] > 0,
        "bill",
    )
    visited = sum(1 << k for k, count in enumerate(counts) if count)
    require(
        mask == oracle.mask(order, min(n, 32))
        and not visited & ~mask
        and first == order[0],
        "root prior",
    )
    return (
        action,
        first,
        Counter(
            visits=b, initial=i, recurrent=r, tried=visited.bit_count(), depth=depth
        ),
    )


@dataclass
class Trial:
    task: str
    panel: str
    index: int
    actions: dict
    losses: dict
    deploy: dict
    work: Counter
    span: float


def pool(src, t, j, seed, panel):
    label, index, key, count, clock = tokens(src, "P", 6)
    n = WIDTH[t]
    linear_task = t == "linear"
    require(
        (label, int(index), int(key), int(count)) == (t, j, seed, DRAWS[t])
        and int(clock) > 0,
        "pool identity",
    )
    if linear_task:
        refs, params, expected = linear(seed)
    else:
        refs = list(panels.dispatch(seed) if t == "dispatch" else oracle.roots(t, seed))
    common = Counter(draws=int(count), sample_ns=int(clock))
    work = common.copy()
    fits = {}
    solutions = {}
    for _ in range(6):
        bid, ns, edges, solve_ns, sweeps, residual, ridge, a, b = tokens(src, "B", 10)
        i, ns, edges, solve_ns, sweeps, ridge = map(
            int, (bid, ns, edges, solve_ns, sweeps, ridge)
        )
        require(
            0 <= i < 6
            and i not in fits
            and min(ns, solve_ns) >= 0
            and 0 <= float(residual) <= 1e-12,
            "solve",
        )
        if linear_task:
            ca, cb, regularized = params[i]
            require(
                edges == 0
                and sweeps == 5
                and regularized == ridge
                and abs(ca - float(a)) < 1e-9
                and abs(cb - float(b)) < 1e-9,
                "regression",
            )
        else:
            require(
                int(count) // 48 <= edges <= int(count) // 16
                and 1 <= sweeps <= 1025
                and (a, b, ridge) == ("0", "0", 0),
                "edge count",
            )
        fits[i] = Counter(fit_ns=ns, models=1, edges=edges, ridge=ridge)
        solutions[i] = Counter(
            solve_ns=solve_ns,
            sweeps=sweeps,
            backups=sweeps * (8 if linear_task else edges),
        )
        work.update(fits[i])
        work.update(solutions[i])
    h, sweeps = map(int, tokens(src, "H", 3))
    require(h >= 0 and sweeps == (1 if linear_task else 2), "short horizon")
    solutions[6] = Counter(
        solve_ns=h,
        sweeps=sweeps,
        backups=sweeps * (8 if linear_task else fits[5]["edges"]),
    )
    work.update(solutions[6])
    actions = {}
    deploy = {}
    scores = {}
    for _ in PARTS:
        name, cache_ns, read_ns, scan_ns, *xs = tokens(src, "D", 5 + POOL)
        require(name in PARTS and name not in scores, "forecast identity")
        cache, read, scan = map(int, (cache_ns, read_ns, scan_ns))
        require(
            min(cache, read, scan) >= 0
            and scan > 0
            and ((read == 0 and cache == 0) if linear_task else read > 0),
            "decision clock",
        )
        require(
            cache == 0
            if linear_task or name in ("Pool", "Short", "r", "Repeat")
            else cache > 0,
            "policy clock",
        )
        work.update(cache_ns=cache, read_ns=read, scan_ns=scan)
        scores[name] = [
            row(v, n, expected[name][i] if linear_task else None)
            for i, v in enumerate(xs)
        ]
        actions[name] = [q.index(max(q)) for q in scores[name]]
        cost = common.copy()
        models = {i for pair in PARTS[name] for i in pair if i != 6}
        for i in models:
            cost.update(fits[i])
        for i in {j for _, j in PARTS[name]}:
            cost.update(solutions[i])
        cost["used"] = (
            sum(BLOCKS[i][1] - BLOCKS[i][0] for i in models) * int(count) // 48
        )
        deploy[name] = cost + Counter(
            cache_ns=cache, infer_ns=scan if linear_task else read, scan_ns=scan
        )
        if name not in BASES:
            continue
        category, ns, nodes, edges = tokens(src, "G", 5)
        ns, nodes, edges = map(int, (ns, nodes, edges))
        require(category == name, "graph")
        if linear_task:
            require((ns, nodes, edges) == (0, 0, 0), "unexpected enumeration")
        else:
            m = nodes - STATES[t]
            require(
                ns > 0
                and 0 <= m <= int(count) // 48
                and edges == fits[PARTS[name][0][0]]["edges"] + m,
                "graph size",
            )
        graph = Counter(graph_ns=ns, nodes=nodes, graph_edges=edges)
        work.update(graph)
        orders = []
        for q, (_, key, _) in zip(scores[name], refs, strict=True):
            order = list(range(n))
            oracle.Stream(key ^ oracle.WORD).shuffle(order)
            # Standardization precedes the common shuffle.
            sorted_q = oracle.standardized(q)
            peak = max(sorted_q)
            weights = [
                struct.unpack("f", struct.pack("f", math.exp(v - peak)))[0]
                for v in sorted_q
            ]
            orders.append(sorted(order, key=lambda i: -weights[i]))
        actions[name + "Prior"] = [o[0] for o in orders]
        for _ in range(2):
            method, time, *rows = tokens(src, "S", 3 + POOL)
            require(
                method in SEARCH
                and method not in actions
                and SEARCH[method][0] == name
                and int(time) > 0,
                "search tag",
            )
            request = Counter(infer_ns=int(time))
            actions[method] = []
            for item, order in zip(rows, orders, strict=True):
                a, _, extra = search(item, order, n, SEARCH[method][1])
                actions[method].append(a)
                request.update(extra)
            deploy[method] = cost + graph + request
            work.update(request)
    for i in range(POOL):
        require(
            all(
                (a + b) / 2 == c
                for a, b, c in zip(
                    scores["q"][i], scores["r"][i], scores["Mean"][i], strict=True
                )
            ),
            "Mean",
        )
    truth = []
    for state, search_seed, exact in refs:
        s, k, v = tokens(src, "R", 4)
        require((int(s), int(k)) == (state, search_seed), "state or seed")
        truth.append(row(v, n, exact))
    losses = {
        k: tuple(max(q) - q[a] for q, a in zip(truth, acts, strict=True))
        for k, acts in actions.items()
    }
    return Trial(
        t,
        panel,
        j,
        actions,
        losses,
        deploy,
        work,
        math.fsum(max(q) - min(q) for q in truth),
    )


class Data(dict):
    def panel(self, path, which, salt):
        for worker in (0, 1):
            with gzip.open(
                path / f"{which}-{worker}.gz", "rt", encoding="ascii"
            ) as src:
                for t, j, key in jobs(which, salt, worker):
                    self.setdefault(t, []).append(pool(src, t, j, key, which))
                require(next(src, None) is None, "trailing records")
        return self
