"""Check direct controls, measured trees, and two independent optimal solvers."""

import gzip
import hashlib
from dataclasses import dataclass
from itertools import product

from evidence import FIXED, Pick, tree_record, work
from world import Stream, World, jobs, require


def verify_simple(g, p, v, b, entry):
    _, code, action, counters, ns = entry
    rows = steps = nroll = nprobes = 0

    def heuristic(s):
        nonlocal nprobes
        order, tests = g.rank(s, True)
        nprobes += tests
        return order

    def step(s, a):
        nonlocal steps
        steps += 1
        return g.step(s, a)

    def value(s):
        nonlocal rows, nroll, nprobes
        score, path, n = g.rollout(s, v)
        rows += 1
        nroll += len(path)
        nprobes += n
        return score

    if code in ("Z", "I"):
        rows = 1
        chosen = (heuristic(g.start) if p or code == "I" else g.actions(g.start))[0]
    elif code == "A":
        rows = 1
        prior, nprobes = g.priors(g.start, p)
        scores = {}
        for a in prior:
            t, r = step(g.start, a)
            scores[a] = (r + value(t), prior[a], -a)
        chosen = max(scores, key=scores.get)
    elif code in ("B1", "B4"):
        beam = [(0, g.start, None, 0)]
        best = float("-inf")
        while beam and steps < b:
            layer = []
            for _, s, first, cost in beam:
                for a in heuristic(s):
                    nxt, r = step(s, a)
                    q = cost + r + value(nxt)
                    lead = a if first is None else first
                    if q > best:
                        best, chosen = q, lead
                    layer.append((q, nxt, lead, cost + r))
                    if steps == b:
                        break
                if steps == b:
                    break
            beam = sorted(layer, key=lambda x: -x[0])[: int(code[-1])]
    else:
        require(code == "AB", "control")

        def negamax(s, left, lo, hi, sign):
            if not left or g.terminal(s) is not None:
                return sign * value(s), None
            best = -2
            for a in heuristic(s):
                if steps >= b:
                    return None
                child = negamax(step(s, a)[0], left - 1, -hi, -lo, -sign)
                if child is None:
                    return None
                if -child[0] > best:
                    best, move = -child[0], a
                lo = max(lo, best)
                if lo >= hi:
                    break
            return best, move

        for limit in range(1, 17):
            x = negamax(g.start, limit, -2, 2, 1)
            if x is None:
                break
            chosen = x[1]
    require(int(action) == chosen and int(ns) > 0, "direct action or time")
    require((rows, steps, nroll, nprobes) == work(counters), "direct work")
    return Pick({"ON": chosen}, work(counters), int(ns))


@dataclass(slots=True)
class Setting:
    task: str
    i: int
    p: int
    v: int
    b: int
    y: dict
    rows: dict

    @property
    def span(self):
        if self.task == "F":
            return 2
        return max(self.y.values()) - min(self.y.values())

    def regret(self, a):
        return (max(self.y.values()) - self.y[a]) / (self.span or 1)


def read(text, labels, keys):
    data = iter(line.split() for line in text.splitlines() if line)
    checks = iter(line.split() for line in labels.splitlines() if line)
    observations = []
    solver = {"L": 0, "F": 0}
    for key in keys:
        task, i, _, seed, play = key.split()
        for stream in (data, checks):
            header = next(stream)
            require(
                header[:-1] == ["C", *key.split()] and int(header[-1]) >= 0,
                "seed order",
            )
        g = World(task, int(seed))
        rng = Stream(int(play))
        ns, packed = next(checks)
        solver[task] += int(ns)
        y = g.labels()
        require(
            int(ns) > 0
            and packed == ",".join(f"{a}:{score}" for a, score in y.items()),
            "exact answers",
        )
        for p, v, b in product([0, 1], [0, 1], [32, 128]):
            require(next(data) == ["B", str(p), str(v), str(b)], "block")
            names = [*FIXED, "Z", "I", "A", *(("B1", "B4") if g.route else ("AB",))]
            rng.shuffle(names)
            rows = {}
            for code in names:
                entry = next(data)
                require(
                    entry[:2] == ["S" if code in FIXED else "D", code], "method order"
                )
                try:
                    row = (
                        tree_record(g, entry, p, v, b)
                        if code in FIXED
                        else verify_simple(g, p, v, b, entry)
                    )
                except Exception as exc:
                    raise ValueError((key, p, v, b, code)) from exc
                rows[code] = row
            if g.route:
                scores = rows["T16"].scores
                require(
                    max(x[4] for x in scores.values()) >= scores[rows["A"].action][6]
                    and all(x[1] <= x[4] <= y[a] for a, x in scores.items()),
                    "retained plan",
                )
            observations.append(Setting(task, int(i), p, v, b, y, rows))
    require(next(data, None) is None and next(checks, None) is None, "extra input")
    return observations, solver


def unpack(records, name):
    path = records / name
    return gzip.decompress(path.read_bytes()).decode("ascii")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stage(records, salts, name, *, check=True):
    names = [f"{name}-{mode}.gz" for mode in ("search", "labels")]
    if check:
        from world import HERE

        for filename in names:
            expected = dict(
                line.split()[::-1]
                for line in (HERE / "records.sha256").read_text().splitlines()
            )
            require(
                digest((records / filename).read_bytes()) == expected[filename],
                "records",
            )
    return read(*(unpack(records, f) for f in names), jobs(salts, name))
