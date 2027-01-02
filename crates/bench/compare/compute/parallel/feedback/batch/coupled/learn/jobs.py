"""Train, reload and audit paired work on the frozen stages of the game study."""
# usage: python3 -BS jobs.py STAGE ROOT WORKER OUTPUT [--previous DIR] [--seed PATH] [--short]

import argparse
import hashlib
import json
import math
import re
import struct
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from interpret import Stream, plan
from joint import check

METHODS = [
    "Match",
    "Cross4",
    "Cross3",
    "Mean",
    "Mean4",
    "Mean3",
    "Ordered",
    "Plain4",
    "Direct4",
    "Subset",
    "Hajek",
    "Hajek4",
    "Jack4",
    "Log",
    "Log4",
    "Top",
    "Top4",
    "Quota",
    "Ridge",
    "TopRidge",
    "QuotaRidge",
    "DenseRidge",
    "Dense",
    "Dense4",
    "Stratified",
    "Prior",
    "Power",
    "Context4",
]
PRIMARY = ["Match", "Cross4", "Cross3", "Mean4", "Mean3"]
SAME = ["Direct4", "Hajek4", "Log4"]
CAP = [*SAME, "Jack4", "Top4", "Plain4", "Prior", "Power"]
FULL = ["Dense", "Dense4", "Stratified", "DenseRidge"]
ALL = [m for m in METHODS if m not in [*PRIMARY, *FULL, "Mean", "Ordered", "Context4"]]
STAGES = {"smoke": 1, "dev": 4, "select": 8, "fit": 8}
BOUNDS = {1: (6171993, 45605201), 2: (2270549, 123967790)}
HEADER = struct.Struct("<4Q")
ROW = struct.Struct("<2Qq2Q24d")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key(name, path):
    spec = (HERE / "precision-plan.md").read_text()
    want = re.findall(rf"\| {name} \| `([0-9a-f]{{64}})` \|", spec)
    check(want == [sha(path)], ("seed commitment", name))
    value = path.read_bytes()
    check(len(value) == 32, "material length")
    return value


def seed(material, j):
    return int.from_bytes(
        hashlib.sha256(material + f"student/{j}".encode()).digest()[:8], "big"
    )


def menus(paths):
    for path in paths:
        with path.open("rb") as data:
            for _ in range(48):
                group, game, phase, n = HEADER.unpack(data.read(HEADER.size))
                check(0 < n <= 362, "width")
                yield (
                    (group, game, phase),
                    list(ROW.iter_unpack(data.read(n * ROW.size))),
                )
            check(not data.read(1), "trailing input")


def power(panel, beta):
    stats = []
    for _, rows in menus(panel):
        total = sum(r[1] for r in rows)
        p = [r[1] / total for r in rows]
        logits = list(map(math.log, p))
        mass = [r[1] * r[2 + beta] for r in rows]
        target = math.fsum(a * b for a, b in zip(logits, mass, strict=True)) / sum(mass)
        stats.append((logits, target))
    a, b = 0.0, 2.0
    for _ in range(60):
        t = (a + b) / 2
        values = []
        for logits, target in stats:
            scores = [math.exp(t * v) for v in logits]
            values.append(
                math.fsum(v * w for v, w in zip(logits, scores, strict=True))
                / math.fsum(scores)
                - target
            )
        if math.fsum(values) < 0:
            a = t
        else:
            b = t
    return (a + b) / 2


def streams(seed, n):
    rng = Stream(seed)
    init = rng.word()
    swaps = Stream(rng.word())
    order = list(range(n))
    for pos in range(n - 1, 0, -1):
        j = swaps.rank(pos + 1)
        order[pos], order[j] = order[j], order[pos]
    return init, [(i, *(rng.word() for _ in range(4))) for i in order]


def charge(seed, counts, beta):
    _, schedule = streams(seed, len(counts))
    total = used = roots = steps = 0
    active = False
    for j, (i, base, *_) in enumerate(schedule):
        row = counts[i]
        d = len(plan((row, 4, *BOUNDS[beta], (), ()), Stream(base))[0])
        total += d
        if total - used >= len(row):
            used += len(row)
            roots += 1
            active = True
        if j % 8 == 7:
            steps += active
            active = False
    return total, used, roots, steps


def charges(jobs, paths, costs):
    counts = [[r[1] for r in rows] for _, rows in menus(paths)]
    work = {}
    for j, name, beta, _, s in jobs:
        sched, n, labels, forward, backward, updates, wide, credit, saturated, ns = (
            costs[j]
        )
        check(ns >= 0 and 0 <= wide <= n and 0 <= saturated <= forward, "counter")
        if name in ["Prior", "Power"]:
            check(not any(costs[j][:-1]), "no training")
            continue
        expected = len(counts)
        steps = expected // 8
        rest = 0
        if name in FULL:
            paid, total = 0, sum(map(len, counts))
        else:
            if (s, beta) not in work:
                work[s, beta] = charge(s, counts, beta)
            paid, quota, selected, batches = work[s, beta]
            total = paid
            if name.startswith("Quota"):
                expected, total, rest, steps = selected, quota, paid - quota, batches
        check(
            (sched, labels, n, credit) == (paid, total, expected, rest),
            (name, j, "labels or roots"),
        )
        if name.endswith("Ridge"):
            check(forward == backward == updates == 0, "normal equations")
        else:
            check(
                forward == labels and updates == steps and backward <= forward,
                (j, "model"),
            )
        if name in ["Match", "Stratified"] or name.endswith(("4", "3")):
            cap = 3 if name.endswith("3") else 4
            check(backward <= cap * n, (j, "backward cap"))


def data(root, stage, short=False):
    legacy = sorted((root / "legacy").glob("panel-*.bin"))
    check(len(legacy) == 7, "legacy groups")
    if stage == "smoke":
        return legacy[:1], legacy[1:2]
    extra = []
    check(not short or stage in {"dev", "select"}, "short diagnostic stage")
    if not short:
        extra = sorted((root / "fit").glob("panel-*.bin"))
        check(len(extra) == 16, "training groups")
    if stage == "fit":
        return legacy + extra, []
    return legacy[:4] + extra, legacy[4:5] if stage == "dev" else legacy[5:]


def grid(name, stage, beta, legacy):
    if name == "Prior":
        return [1.0]
    if name == "Power":
        return [1.05 if stage == "smoke" else power([legacy / "panel-04.bin"], beta)]
    if stage == "smoke":
        return [0.003]
    if name.endswith("Ridge"):
        return [1e-8, 1e-5, 0.001, 0.1, 1.0, 10.0]
    return [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03]


def schedule(stage, material, root, previous=None):
    chosen = None
    if stage in {"select", "fit"}:
        chosen = json.loads((previous / "next.json").read_text())
    rows = []
    for beta in BOUNDS:
        for name in METHODS:
            if chosen is None:
                rates = grid(name, stage, beta, root / "legacy")
            else:
                rates = chosen[str(beta)][name]
            for rate in rates:
                for j in range(STAGES[stage]):
                    rows.append((len(rows), name, beta, rate, seed(material, j)))
    return rows


def inputs(rows):
    return "".join(" ".join(map(str, row)) + "\n" for row in rows).encode()


def invoke(worker, action, folder, paths, record, rows):
    with record.open("xb") as log:
        subprocess.run(
            [worker, action, folder, *paths], input=inputs(rows), stdout=log, check=True
        )


def audit_costs(rows, train, path):
    costs = {}
    with path.open() as log:
        for job, line in zip(rows, log, strict=True):
            j, *c = map(int, line.split())
            check(j == job[0] and len(c) == 10, "training log")
            costs[j] = c
    charges(rows, train, costs)
    return costs


def outcomes(path, rows, tests):
    ids = [index for index, _ in menus(tests)]
    with path.open() as log:
        for job in rows:
            for j, index in enumerate(ids):
                raw = next(log).split()
                check(
                    len(raw) == 12 and tuple(map(int, raw[:5])) == (job[0], j, *index),
                    "evaluation row",
                )
                kl, tv, value, regret = map(float, raw[5:9])
                action, prior, best = map(int, raw[9:])
                check(
                    -1e-12 <= kl < math.inf
                    and 0 <= tv <= 1.0000000001
                    and abs(value) <= 1.0000000001
                    and 0 <= regret <= 2,
                    "bad score",
                )
                check(
                    0 <= action <= 361 and prior in (0, 1) and best == int(regret == 0),
                    "decision",
                )
                yield job, index, (kl, tv, value, regret, action, prior, best)
        check(not log.read(), "extra evaluations")


def save(path, record):
    with path.open("x") as out:
        json.dump(record, out, indent=2, allow_nan=False)
        print(file=out)


def select(stage, folder, rows, tests):
    losses = defaultdict(list)
    for (_, name, beta, rate, _), _, measures in outcomes(
        folder / "evaluation", rows, tests
    ):
        losses[beta, name, rate].append(measures[0])
    means = {k: fmean(v) for k, v in losses.items()}
    selected = {}
    locks = {}
    table = {}
    for beta in BOUNDS:
        rates = {}
        targets = {}
        for name in METHODS:
            pairs = sorted(
                (value, rate)
                for (b, m, rate), value in means.items()
                if b == beta and m == name
            )
            table[f"{beta} {name}"] = pairs
            targets[name] = pairs[0]
            rates[name] = [rate for _, rate in pairs[: 2 if stage == "dev" else 1]]
        selected[beta] = rates
        groups = [PRIMARY, CAP, ALL, SAME]
        locks[beta] = [min(names, key=lambda x: (*targets[x], x)) for names in groups]
    save(folder / "means.json", table)
    save(folder / "next.json", selected)
    if stage == "select":
        save(folder / "locks.json", locks)


def run(stage, root, worker, folder, previous=None, material=None, short=False):
    train, tests = data(root, stage, short)
    kind = "time" if stage == "fit" else stage
    source = key(kind, material or root.parent / (kind + ".seed"))
    rows = schedule(stage, source, root, previous)
    print(stage, len(rows), len(train), len(tests), sha(worker), flush=True)
    out = folder / "models"
    out.mkdir(parents=True)
    (folder / "jobs").write_bytes(inputs(rows))
    invoke(worker, "train", out, train, folder / "cost", rows)
    audit_costs(rows, train, folder / "cost")
    if tests:
        invoke(worker, "score", out, tests, folder / "evaluation", rows)
        select(stage, folder, rows, tests)
    receipt = "".join(f"{sha(out / f'{j}.bin')}  models/{j}.bin\n" for j, *_ in rows)
    (folder / "weights.sha256").write_text(receipt)
    print("models", sha(folder / "weights.sha256"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=STAGES)
    cli.add_argument("root", type=Path)
    cli.add_argument("worker", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--previous", type=Path)
    cli.add_argument("--seed", type=Path)
    cli.add_argument("--short", action="store_true")
    args = cli.parse_args()
    if (args.stage in {"select", "fit"}) != (args.previous is not None):
        cli.error("select and fit need the preceding result")
    run(
        args.stage,
        args.root,
        args.worker,
        args.output,
        args.previous,
        args.seed,
        args.short,
    )
