"""Reconstruct paths, greedy choices, optimal suffixes, and exported policies."""

import math
import struct
from functools import lru_cache

K = 1 << 20
SCALE = 32 * K
CONTROLS = ("greedy", "improve", "search", "reuse", "dp")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def draw(seed, i):
    mask = (1 << 64) - 1
    z = (seed + (i + 1) * 0x9E3779B97F4A7C15) & mask
    for shift, factor in ((30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)):
        z = ((z ^ (z >> shift)) * factor) & mask
    return ((z ^ (z >> 31)) >> 11) / 2**53


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def floats(bits, n):
    require(len(bits) == n, "width")
    values = struct.unpack(f"<{n}f", struct.pack(f"<{n}I", *bits))
    require(all(map(math.isfinite, values)), "nonfinite score")
    return values


class Course:
    def __init__(self, task, seed, i, shift):
        self.storage = task == "storage"
        self.limit, self.start = (3, 1) if self.storage else (8, 8)
        self.items = []
        for j in range(16 * i, 16 * i + 16, 2):
            size = 1 + int(5 * draw(seed, j))
            u = 1 + int(K * draw(seed, j + 1))
            if shift:
                if not self.storage:
                    u = (u + (size * K) // 5) // 2
                elif self.items:
                    u = (u + 3 * self.items[-1][1]) // 4
            self.items.append((0 if self.storage else size, u))
        self.key = tuple(self.items)
        self.edges = sum(
            len(self.options(t, x)) for t in range(8) for x in range(self.limit + 1)
        )
        self.exact = lru_cache(None)(self.optimal)

    def options(self, t, x):
        size, u = self.items[t]
        menu = {0: (x, 0)}
        if self.storage:
            if x < 3:
                menu[1] = (x + 1, -4 * u)
            if x:
                menu[2] = (x - 1, 3 * u)
        elif size <= x:
            menu[1] = (x - size, 4 * u)
        return menu

    def optimal(self, t, x):
        if t == 8:
            return 0
        return max(v + self.exact(t + 1, y) for y, v in self.options(t, x).values())

    def scores(self, t, x, exact):
        result = {}
        for a, (y, value) in self.options(t, x).items():
            if exact:
                value += self.exact(t + 1, y)
            else:
                for j in range(t + 1, 8):
                    menu = self.options(j, y)
                    y, gain = max(menu.values(), key=lambda item: item[1])
                    value += gain
            result[a] = value
        return result

    def inputs(self, t, x):
        items = self.items[t:]
        features = [
            f32(x / self.limit),
            (8 - t) / 8,
            *[p / K for _, p in items],
            *([0.0] * t),
        ]
        if not self.storage:
            features.extend([*[f32(s / 5) for s, _ in items], *([0.0] * t)])
        return features

    def replay(self, method, packed, weights):
        code, value = packed
        require(type(code) is int and 0 <= code < 3**8, "path encoding")
        x = self.start
        total = edges = legal = invalid = 0
        for t in range(8):
            options = self.options(t, x)
            a = code // 3 ** (7 - t) % 3
            require(a in options, "illegal decision")
            legal += len(options)
            if weights is not None:
                scores = forward(weights, self.inputs(t, x))
                invalid += (
                    max(range(len(scores)), key=scores.__getitem__) not in options
                )
                expected = max(options, key=scores.__getitem__)
            elif method == "greedy":
                expected = max(options, key=lambda k: options[k][1])
            elif method in ("improve", "dp"):
                scores = self.scores(t, x, method == "dp")
                expected = max(scores, key=scores.get)
                edges += len(options) * (8 - t)
            else:
                expected = a
            require(expected == a, "action")
            x, v = options[a]
            total += v
        require(total == value, "return")
        return total, self.edges if method == "dp" else edges, legal, invalid


def forward(w, x):
    offset = len(x) * 16
    units = 3 if len(x) == 10 else 2
    y = [0.0] * units
    for j in range(16):
        z = w[offset + j]
        for i, u in enumerate(x):
            z += u * w[i * 16 + j]
        if z > 0:
            for k in range(units):
                y[k] += z * w[offset + 16 + j * units + k]
    return [v + b for v, b in zip(y, w[-units:], strict=True)]


def check_work(key, work, n, edges, legal):
    require(len(work) == 7 and all(type(x) is int and x >= 0 for x in work), "work")
    roots, played, rewards, visits, actions, covered, peak = work
    if key in ("S", "search", "reuse"):
        require(roots == 8 * n and 0 < covered <= actions == legal, "search width")
        require(0 < visits <= roots * (64 if key == "reuse" else 16), "visits")
        require(min(played, rewards, peak) > 0, "search work")
    else:
        require(work == [0, edges, 0, 0, 0, 0, 0], "planner work")


def verify(row, args):
    require(row["args"] == args, "request")
    task, stage = args[:2]
    train, behavior, evaluation = map(int, (args[3], args[4], args[7]))
    test = stage in ("a", "b")
    size = 64 if test else 32
    teachers = row["teachers"]
    expected = {
        f"{k}{r}"
        for j, k in enumerate("CSF")
        for r in ("01" if args[8] == "both" else args[8][j])
    }
    require(set(teachers) == set("CSF") and set(row["networks"]) == expected, "fits")
    require(set(row["deploy"]) == set(CONTROLS) | expected, "deployment")
    paths = [Course(task, train, i, False) for i in range(128)]
    training = {p.key for p in paths}
    require(len(training) == 128, "training path collision")
    roots = cols = branches = forced = 0
    examples = []
    states = set()
    quality = {k: [0, 0] for k in "CSF"}
    for p in paths:
        x = p.start
        for t in range(8):
            menu = p.options(t, x)
            cols += len(menu)
            forced += len(menu) == 1
            branches += len(menu) * (8 - t)
            q = p.scores(t, x, True)
            c = p.scores(t, x, False)
            features = tuple(p.inputs(t, x))
            states.add(features)
            if roots < 32:
                examples.append(features)
            for key, scores in (("C", c), ("S", None), ("F", q)):
                a = teachers[key]["labels"][roots]
                require(
                    a in menu and (scores is None or a == max(scores, key=scores.get)),
                    "label",
                )
                quality[key][0] += int(q[a] == max(q.values()))
                quality[key][1] += max(q.values()) - q[a]
            x = tuple(menu.values())[int(draw(behavior, roots) * len(menu))][0]
            roots += 1
    for key, item in teachers.items():
        require(len(item["labels"]) == 1024, "training roots")
        edges = sum(p.edges for p in paths) if key == "F" else branches
        check_work(key, item["work"], 128, edges, cols)
    models = {}
    errors = []
    for key, fit in row["networks"].items():
        outputs = 3 if task == "storage" else 2
        w = floats(fit["w"], 16 * (len(examples[0]) + 1) + 17 * outputs)
        models[key] = w
        scores = [z for x in examples for z in forward(w, x)]
        probes = floats(fit["probe"], outputs * 32)
        require(floats([fit["loss"]], 1)[0] >= 0, "loss")
        errors.append(max(abs(u - v) for u, v in zip(scores, probes, strict=True)))
    require(max(errors) <= 2e-5, "exported network")
    clocks = row.pop("ns")
    require(
        set(clocks["prepare"]) == set(teachers) | expected
        and set(clocks["deploy"]) == set(row["deploy"]),
        "timing keys",
    )
    require(
        all(
            type(n) is int and n > 0
            for n in (clocks["paths"], clocks["behavior"], *clocks["prepare"].values())
        ),
        "timing",
    )
    observed = {}
    collisions = {"forced": forced}
    for mode in range(1 + test):
        tests = [Course(task, evaluation, i, mode == 1) for i in range(size)]
        require(
            len({p.key for p in tests} | training) == 128 + size,
            "evaluation path collision",
        )
        collisions[mode] = sum(
            tuple(p.inputs(t, x)) in states
            for p in tests
            for t in range(8)
            for x in range(p.limit + 1)
        )
        for key, views in row["deploy"].items():
            ns = clocks["deploy"][key]
            require(
                len(views) == len(ns) == 1 + test
                and type(ns[mode]) is int
                and ns[mode] > 0,
                "deployment clocks",
            )
            actions, work = views[mode]
            values, edges, legal, invalid = zip(
                *(
                    p.replay(key, a, models.get(key))
                    for p, a in zip(tests, actions, strict=True)
                ),
                strict=True,
            )
            check_work(key, work, size, sum(edges), sum(legal))
            observed[key, mode] = values
            collisions[key, mode] = sum(invalid)
        require(
            observed["dp", mode] == tuple(p.exact(0, p.start) for p in tests), "oracle"
        )
    return observed, quality, clocks, collisions, max(errors)
