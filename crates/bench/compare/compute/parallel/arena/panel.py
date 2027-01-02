"""Construct the common workload, run the worker, and check every response."""

import gzip
import json
import subprocess
import sys
from hashlib import sha256
from io import BytesIO
from itertools import product
from typing import NamedTuple

from methods import (
    HERE,
    WORKER,
    Decision,
    K,
    parse_row,
    python_methods,
    request,
    run_python,
)
from tasks import (
    ACTIONS,
    BUDGETS,
    CASES,
    SCALE,
    STAGES,
    TASKS,
    Table,
    best,
    diagnostics,
    graph,
    instance,
    number,
    require,
    solve,
)


def sha(data):
    return sha256(data).hexdigest()


def encode(data):
    return (
        json.dumps(data, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def order(methods, salt, key):
    return sorted(methods, key=lambda x: (number(salt, f"{key}/{x}"), x))


class Case(NamedTuple):
    task: str
    index: int
    flags: tuple
    budget: int
    q: tuple
    continued: tuple
    plays: dict

    def return_of(self, method, fixed=False):
        label = self.continued if fixed else self.q
        return label[self.plays[method].action]

    def loss(self, method):
        return max(self.q) - self.return_of(method)


def inputs(world, i, seed, salt):
    """No scores are required to enumerate or serialize cases."""
    maps = [graph(world, f) for f in (0, 1)]
    for flags, budget in product(CASES, BUDGETS):
        p, v, f = flags
        table = Table(maps[f], p, v)
        key = f"{world.task}-{i}-{p}{v}{f}-{budget}"
        names = order(WORKER, salt, key)
        command = request(key, table, budget, seed, names)
        yield key, flags, budget, maps[f], table, names, command


def worker(program, specs):
    response = subprocess.run(
        [program],
        input="".join(spec[-1] for spec in specs),
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=180,
    ).stdout
    require(response.endswith("\n"), "worker output truncated")
    lines = iter(response.splitlines())
    result = []
    for key, _, b, rows, _, names, _ in specs:
        group = []
        for m in names:
            x = parse_row(key, m, next(lines, ""))
            x.validate(b, len(rows))
            group.append(x)
        result.append(group)
    require(next(lines, None) is None, "surplus worker output")
    return result


def collect(program, folder, stage, salt, size, first=0):
    path = folder / (stage + ".jsonl.gz")
    with (
        path.open("xb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as out,
    ):
        for i, t in product(range(first, first + size), TASKS):
            world, seed = instance(salt, t, i)
            specs = list(inputs(world, i, seed, salt))
            native = worker(program, specs)
            for (key, _, b, rows, table, _, command), pieces in zip(
                specs, native, strict=True
            ):
                for m in order(python_methods(b), salt, key):
                    value = run_python(table, rows, m, b, seed)
                    value.validate(b, len(rows))
                    pieces.append(value)
                out.write(encode([key, sha(command.encode()), pieces]))


def check_recursive(table, seed, x):
    """Compare a worker decision with the decimal solver on the same offsets.

    Add accumulated payments to each estimate because the reference implements terminal utilities. Translation leaves its probabilities fixed.
    """
    sys.path.insert(0, str(HERE.parent / "recursive"))
    try:
        import rmcts
    finally:
        sys.path.pop(0)
    table.reset()

    def step(node, a):
        state, paid = node
        r, _, child = table.step(state, a, None)
        return child, paid + r

    def infer(states):
        for s, paid in states:
            _, value = table.predict(s)
            yield table.weights[s], value + paid

    def offset(lane, path):
        # Traversal consumes one row per credit.
        z = seed ^ ((table.calls * 0x9E3779B9) & 0xFFFFFFFF)
        for n, k in ((16, 0x7FEB352D), (15, 0x846CA68B)):
            z = ((z ^ (z >> n)) * k) % (1 << 32)
        return (((z ^ (z >> 16)) >> 16) + 0.5) / 65536

    (ref,), cost = rmcts.recursive(
        [(0, 0)],
        x.steps + 1,
        float(x.method[1:]),
        describe=lambda state: (1, None, ACTIONS),
        step=step,
        infer=infer,
        offset=offset,
    )
    require(
        (cost.rows, cost.edges, cost.max_depth, table.padded)
        == (x.predictions, x.steps, x.depth, x.padding)
        and tuple(x.counts) == ref.counts
        and abs(ref.value - x.value) < 1e-9
        and max(abs(a - b) for a, b in zip(x.policy, ref.policy, strict=True)) < 1e-9
        and max(ref.policy) - ref.policy[x.action] < 1e-9,
        "recursive reference",
    )


def validate(plays, table, rows, budget):
    for p in plays.values():
        p.validate(budget, len(rows))
    require(plays["Direct"].action == best(table.weights[0]), "direct policy")
    target = solve(rows)[0]
    v = plays["Solve"]
    require(
        v.action == best(target) and v.value == max(target) / SCALE, "model solution"
    )
    for width in ("4", "16"):
        require(
            len({plays[m + width].seen for m in "TWM"}) == 1, "initial search support"
        )
    require(
        len({(tuple(plays[m].counts), plays[m].depth, plays[m].padding) for m in K})
        == 1,
        "recursive allocation",
    )
    shared = ["A10", "A2", "Aoff"] + (["B10", "B2", "Boff"] if budget == 390 else [])
    require(len({plays[m].seen for m in shared}) == 1, "shared initial candidates")


def signature(p):
    """Integer work, support, path counts, and decisions for fresh replay."""
    return (
        p.method,
        p.action,
        p.steps,
        p.predictions,
        p.depth,
        p.seen,
        p.padding,
        p.parents,
        p.counts,
        p.menu,
        p.particles,
        p.batches,
        p.distinct,
    )


def read(folder, stage, salt, seen, *, size=None, chunks=None):
    """Produce one observation per setting. Only this offline path reads labels."""
    cases = []
    forecasts = {t: [] for t in TASKS}
    digest = sha256()
    files = chunks or [folder / (stage + ".jsonl.gz")]
    packed = BytesIO(b"".join(f.read_bytes() for f in files))
    with gzip.open(packed, "rb") as f:
        for i, t in product(range(size or STAGES[stage]), TASKS):
            world, seed = instance(salt, t, i)
            require(world.identity not in seen, "duplicate world")
            seen.add(world.identity)
            truth = graph(world, False)
            values = solve(truth)
            q = values[0]
            continued = solve(truth, greedy=True)[0]
            forecasts[t].append(diagnostics(truth, values))
            for key, flags, b, rows, table, names, command in inputs(
                world, i, seed, salt
            ):
                line = f.readline()
                require(line.endswith(b"\n"), "missing or truncated record")
                label, fingerprint, raw = json.loads(line)
                require(
                    label == key and fingerprint == sha(command.encode()),
                    "input digest or order",
                )
                decisions = [Decision(*v) for v in raw]
                require(
                    [p.method for p in decisions]
                    == names + order(python_methods(b), salt, key),
                    "missing or repeated decision",
                )
                plays = {p.method: p for p in decisions}
                validate(plays, table, rows, b)
                if i == 0 and flags in ((0, 0, 0), (1, 1, 1)):
                    for m in K:
                        check_recursive(table, seed, plays[m])
                cases.append(Case(t, i, flags, b, q, continued, plays))
                digest.update(
                    encode([key, fingerprint, [signature(p) for p in decisions]])
                )
        require(not f.read(1), "extra record")
    return cases, forecasts, digest.hexdigest()
